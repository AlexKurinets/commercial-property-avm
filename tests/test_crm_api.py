import uuid
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from avm import crm, ingest
from avm.features import Snapshot
from mockpipedrive.app import app as mock_app

TODAY = date(2024, 12, 31)


def req(conn, **over):
    addr = conn.execute("SELECT address FROM parcels WHERE asset_class = 'industrial' ORDER BY parcel_id OFFSET 7 LIMIT 1"
                        ).fetchone()["address"]
    base = dict(request_id=str(uuid.uuid4()), contact_name="Dana Whitfield", email="dana.whitfield@example.com",
                phone="555-0142", company="Calder Capital LLC", address=addr)
    return dict(base, **over)


def deals_with(request_id):
    return [d for d in mock_app.state.s.deals.values() if request_id in map(str, d.get("custom_fields", {}).values())]


def test_web_request_is_idempotent(conn, engine, client):
    r = req(conn)
    a = crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
    b = crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
    assert a["status"] == b["status"] and b.get("duplicate")
    assert conn.execute("SELECT count(*) AS n FROM web_requests WHERE request_id = %s", (r["request_id"],)).fetchone()["n"] == 1
    assert len(deals_with(r["request_id"])) == 1


def test_pipedrive_outage_is_retried_without_duplicates(conn, engine, client):
    r = req(conn)
    mock_app.state.s.fail_next = 50
    crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
    row = conn.execute("SELECT crm_status, crm_attempts FROM web_requests WHERE request_id = %s", (r["request_id"],)).fetchone()
    assert row["crm_status"] == "failed"
    mock_app.state.s.fail_next = 0
    out = crm.retry_failed(conn, client)
    assert out["synced"] >= 1
    assert len(deals_with(r["request_id"])) == 1


def test_crash_after_deal_creation_does_not_create_a_second_deal(conn, engine, client):
    r = req(conn)
    crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
    conn.execute("UPDATE web_requests SET crm_status = 'pending', deal_id = NULL WHERE request_id = %s", (r["request_id"],))
    crm.sync_request(conn, client, r["request_id"])
    assert len(deals_with(r["request_id"])) == 1


def test_won_deal_becomes_a_confirmed_sale_and_the_later_deed_is_its_duplicate(conn, engine, client, snap):
    r = req(conn)
    crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
    deal_id = conn.execute("SELECT deal_id FROM web_requests WHERE request_id = %s", (r["request_id"],)).fetchone()["deal_id"]
    sold = date(2024, 12, 20)
    deal = client.mark_won(deal_id, 4_150_000, f"{sold} 15:00:00")
    payload = {"meta": {"action": "change", "entity": "deal", "entity_id": str(deal_id), "id": f"t-{deal_id}"},
               "data": deal, "previous": {"status": "open"}}
    assert crm.handle_pipedrive_webhook(conn, client, payload, TODAY) == "candidate"
    assert crm.handle_pipedrive_webhook(conn, client, payload, TODAY) == "duplicate"
    cid = conn.execute("SELECT candidate_id FROM sale_candidates WHERE deal_id = %s", (deal_id,)).fetchone()["candidate_id"]
    sid = crm.confirm_candidate(conn, cid, "broker-test", TODAY)
    pid = conn.execute("SELECT parcel_id FROM sales WHERE sale_id = %s", (sid,)).fetchone()["parcel_id"]
    deed = pd.DataFrame([dict(record_id=f"DT{deal_id}", parcel_id=pid, sale_date=sold + timedelta(days=2),
                              recorded_date=sold + timedelta(days=30), price=4_150_000, deed_type="warranty",
                              buyer="Yardley Investments LLC", seller="Oakhurst Realty Trust", remarks="")])
    ingest.ingest_batch(conn, Snapshot.load(conn), deed, f"test-{deal_id}", "county-a", date(2025, 1, 1))
    d = conn.execute("SELECT arms_length, duplicate_of, exclusion_reason FROM sales WHERE record_id = %s",
                     (f"DT{deal_id}",)).fetchone()
    assert d["duplicate_of"] == sid and not d["arms_length"]


def test_webhook_without_a_status_change_does_nothing(conn, client):
    payload = {"meta": {"action": "change", "entity": "deal", "entity_id": "1", "id": f"t-noop-{uuid.uuid4()}"},
               "data": {"id": 1, "status": "open", "title": "renamed"}, "previous": {"title": "old"}}
    assert crm.handle_pipedrive_webhook(conn, client, payload, TODAY) == "no action"


# --- HTTP API ---------------------------------------------------------------------------------

@pytest.fixture()
def api(seeded, client, monkeypatch):
    from avm import api as A
    monkeypatch.setattr(A, "pipedrive_client", lambda: client)
    return TestClient(A.app)


KEY = {"X-Api-Key": "dev-broker-key"}


def test_health_names_the_live_model(api):
    h = api.get("/health").json()
    assert h["status"] == "ok" and h["live_model"].startswith("avm-")


def test_broker_endpoints_need_the_key(api):
    assert api.get("/v1/parcels?q=Foundry").status_code == 401
    assert api.get("/v1/parcels?q=Foundry", headers={"X-Api-Key": "wrong"}).status_code == 401


def test_workbench_valuation_and_feedback(api, conn):
    pid = conn.execute("SELECT parcel_id FROM parcels WHERE asset_class = 'retail' ORDER BY parcel_id LIMIT 1").fetchone()["parcel_id"]
    v = api.post("/v1/valuations", json={"parcel_id": pid}, headers=KEY).json()
    assert v["low"] <= v["value"] <= v["high"] and v["comps"]
    items = [{"sale_id": c["sale_id"], "kept": i % 2 == 0} for i, c in enumerate(v["comps"])]
    assert api.post(f"/v1/valuations/{v['valuation_id']}/feedback", json={"broker": "b", "items": items},
                    headers=KEY).json()["saved"] == len(items)
    bad = api.post(f"/v1/valuations/{v['valuation_id']}/feedback", json={"broker": "b", "items": [{"sale_id": -1, "kept": True}]},
                   headers=KEY)
    assert bad.status_code == 422
    assert api.post("/v1/valuations", json={"parcel_id": pid, "as_of": "2030-01-01"}, headers=KEY).status_code == 422


def test_public_estimate_validates_dedupes_and_syncs(api, conn):
    r = req(conn)
    a = api.post("/public/estimate", json=r)
    assert a.status_code == 200 and a.json()["status"] in {"range", "broker_follow_up"}
    b = api.post("/public/estimate", json=r)
    assert b.json() == a.json()
    assert len(deals_with(r["request_id"])) == 1
    assert api.post("/public/estimate", json=dict(r, request_id="not-a-uuid")).status_code == 422
    assert api.post("/public/estimate", json=dict(r, request_id=str(uuid.uuid4()), email="nope")).status_code == 422


def test_public_estimate_is_rate_limited(api, conn, monkeypatch):
    from avm import api as A
    monkeypatch.setattr(A, "LIMITER", A.RateLimiter(2))
    codes = [api.post("/public/estimate", json=req(conn)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_cors_allows_only_listed_origins(api):
    ok = api.options("/public/estimate", headers={"Origin": "http://localhost:8301", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8301"
    no = api.options("/public/estimate", headers={"Origin": "https://elsewhere.example.com", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in no.headers


def test_webhook_needs_basic_auth(api):
    payload = {"meta": {"action": "change", "entity": "deal", "entity_id": "1", "id": "x"}, "data": {}, "previous": {}}
    assert api.post("/webhooks/pipedrive", json=payload).status_code == 401
    assert api.post("/webhooks/pipedrive", json=payload, auth=("pipedrive", "wrong")).status_code == 401
    assert api.post("/webhooks/pipedrive", json=payload, auth=("pipedrive", "dev-webhook-password")).status_code == 200


def test_widget_is_served(api):
    js = api.get("/widget/valuation-widget.js")
    assert js.status_code == 200 and "request_id" in js.text and "sessionStorage" in js.text
    assert "avm-widget" in api.get("/widget/").text


def test_second_deal_for_the_same_sale_is_not_counted_twice(conn, engine, client):
    sold = date(2024, 12, 18)
    ids = []
    r1 = req(conn)
    addr = conn.execute("SELECT address FROM parcels WHERE asset_class = 'office' ORDER BY parcel_id OFFSET 3 LIMIT 1").fetchone()["address"]
    for r in (dict(r1, address=addr), dict(req(conn), address=addr, email="avery.okafor@example.com")):
        crm.handle_web_request(conn, engine, r, TODAY, TODAY, client)
        deal_id = conn.execute("SELECT deal_id FROM web_requests WHERE request_id = %s", (r["request_id"],)).fetchone()["deal_id"]
        deal = client.mark_won(deal_id, 6_200_000, f"{sold} 15:00:00")
        crm.handle_pipedrive_webhook(conn, client, {"meta": {"action": "change", "entity": "deal", "entity_id": str(deal_id),
                                                             "id": f"t2-{deal_id}"}, "data": deal, "previous": {"status": "open"}}, TODAY)
        cid = conn.execute("SELECT candidate_id FROM sale_candidates WHERE deal_id = %s", (deal_id,)).fetchone()["candidate_id"]
        ids.append(crm.confirm_candidate(conn, cid, "broker-test", TODAY))
    assert ids[0] == ids[1]
    pid = conn.execute("SELECT parcel_id FROM parcels WHERE address = %s", (addr,)).fetchone()["parcel_id"]
    n = conn.execute("SELECT count(*) AS n FROM sales WHERE parcel_id = %s AND source = 'crm' AND sale_date = %s",
                     (pid, sold)).fetchone()["n"]
    assert n == 1
