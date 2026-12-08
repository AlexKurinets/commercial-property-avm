"""Website requests into Pipedrive, and won deals back into the training data.

A request is stored first, keyed on the request_id the widget generates, so a retried POST
returns the stored answer instead of valuing the property twice. The Pipedrive sync then runs
as its own step: person (found by email or created), organization, deal with the estimate in
custom fields, and a note listing the top comparables. Before creating a deal it searches for
one carrying the same request ID, which covers a crash between Pipedrive accepting the deal and
our row recording it.

A webhook for a deal that moved to won creates a sale candidate. The price joins the training
data only after a broker confirms it, and the county deed for the same sale, arriving weeks
later, is marked as its duplicate at ingest.
"""
from __future__ import annotations

from datetime import date

from .pipedrive import PipedriveClient, PipedriveError
from .valuation import Engine


def find_parcel(conn, address: str) -> str | None:
    r = conn.execute("SELECT parcel_id FROM parcels WHERE lower(address) = lower(%s)", (address.strip(),)).fetchone()
    return r["parcel_id"] if r else None


def public_answer(row: dict, val: dict | None) -> dict:
    if row["outcome"] == "range" and val:
        return {"request_id": row["request_id"], "status": "range", "low": round(val["low"], -3),
                "high": round(val["high"], -3), "message": "Estimated range based on recent comparable sales. "
                                                           "A broker will follow up with a full opinion of value."}
    return {"request_id": row["request_id"], "status": "broker_follow_up",
            "message": "Thanks. A broker will review this property and call you within one business day."}


def handle_web_request(conn, engine: Engine | None, req: dict, today: date, known_by: date,
                       client: PipedriveClient | None = None, rng=None) -> dict:
    existing = conn.execute("SELECT * FROM web_requests WHERE request_id = %s", (req["request_id"],)).fetchone()
    if existing:
        val = conn.execute("SELECT low, high FROM valuations WHERE valuation_id = %s",
                           (existing["valuation_id"],)).fetchone() if existing["valuation_id"] else None
        return public_answer(existing, val) | {"duplicate": True}
    pid = find_parcel(conn, req["address"])
    vid, outcome, val = None, "broker: address not matched", None
    if pid and engine is not None:
        v = engine.value(conn, pid, today, known_by, rng)
        vid = engine.record(conn, v, "website")
        outcome = "range" if v.published else f"broker: {v.reason}"
        val = {"low": v.low, "high": v.high}
    row = conn.execute(
        "INSERT INTO web_requests (request_id, received_on, contact_name, email, phone, company, address, parcel_id, "
        "valuation_id, outcome) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (request_id) DO NOTHING RETURNING *",
        (req["request_id"], today, req["contact_name"], req["email"], req.get("phone", ""), req.get("company", ""),
         req["address"], pid, vid, outcome)).fetchone()
    if row is None:  # a concurrent duplicate won the race
        return handle_web_request(conn, engine, req, today, known_by, client, rng)
    if client is not None:
        sync_request(conn, client, req["request_id"])
    return public_answer(row, val)


def sync_request(conn, client: PipedriveClient, request_id: str) -> str:
    w = conn.execute("SELECT * FROM web_requests WHERE request_id = %s", (request_id,)).fetchone()
    if w["crm_status"] == "synced":
        return "synced"
    try:
        v = conn.execute("SELECT v.*, m.name AS model_name FROM valuations v JOIN models m USING (model_id) "
                         "WHERE valuation_id = %s", (w["valuation_id"],)).fetchone() if w["valuation_id"] else None
        org_id = None
        if w["company"]:
            org_id = client.find_org(w["company"]) or client.create_org(w["company"])
        person_id = client.find_person_by_email(w["email"]) or \
            client.create_person(w["contact_name"], w["email"], w["phone"], org_id)
        deal_id = client.find_deal_by_request(request_id)
        if deal_id is None:
            custom = {"request_id": request_id, "parcel_id": w["parcel_id"] or ""}
            if v:
                custom.update(avm_value={"value": round(v["value"]), "currency": "USD"},
                              avm_low={"value": round(v["low"]), "currency": "USD"},
                              avm_high={"value": round(v["high"]), "currency": "USD"},
                              avm_published="yes" if v["published"] else "no", avm_model=v["model_name"])
            deal_id = client.create_deal(f"Valuation request: {w['address']}", person_id, org_id,
                                         v["value"] if v else None, custom)
            client.add_note(deal_id, comps_note(conn, w, v))
        conn.execute("UPDATE web_requests SET crm_status = 'synced', crm_attempts = crm_attempts + 1, crm_error = '', "
                     "person_id = %s, org_id = %s, deal_id = %s WHERE request_id = %s",
                     (person_id, org_id, deal_id, request_id))
        return "synced"
    except (PipedriveError, OSError) as e:
        conn.execute("UPDATE web_requests SET crm_status = 'failed', crm_attempts = crm_attempts + 1, crm_error = %s "
                     "WHERE request_id = %s", (str(e)[:300], request_id))
        return "failed"


def comps_note(conn, w: dict, v: dict | None) -> str:
    if not v:
        return f"Website request for {w['address']}. Address not matched to a parcel; broker to follow up."
    rows = conn.execute(
        "SELECT p.address, s.sale_date, s.price, vc.adjusted_psf, vc.score FROM valuation_comps vc "
        "JOIN sales s USING (sale_id) JOIN parcels p ON p.parcel_id = s.parcel_id "
        "WHERE vc.valuation_id = %s AND vc.used ORDER BY vc.rank LIMIT 5", (v["valuation_id"],)).fetchall()
    lines = [f"AVM {v['model_name']}: ${v['value']:,.0f} (80% range ${v['low']:,.0f} to ${v['high']:,.0f}); "
             f"{'shown to owner' if v['published'] else 'not shown to owner: ' + v['reason']}.", "Comparables used:"]
    lines += [f"- {r['address']}, sold {r['sale_date']:%b %Y} for ${float(r['price']):,.0f}, "
              f"adjusted ${r['adjusted_psf']:,.0f}/sf" for r in rows]
    return "\n".join(lines)


def retry_failed(conn, client: PipedriveClient, max_attempts: int = 5) -> dict:
    ids = [r["request_id"] for r in conn.execute(
        "SELECT request_id FROM web_requests WHERE crm_status <> 'synced' AND crm_attempts < %s ORDER BY received_on",
        (max_attempts,))]
    out = {"synced": 0, "failed": 0}
    for rid in ids:
        out[sync_request(conn, client, rid)] += 1
    return out


def handle_pipedrive_webhook(conn, client: PipedriveClient, payload: dict, today: date) -> str:
    meta, data, prev = payload.get("meta", {}), payload.get("data") or {}, payload.get("previous") or {}
    event_id = str(meta.get("id", ""))
    if not event_id or meta.get("entity") != "deal":
        return "ignored"
    deal_id = int(meta.get("entity_id") or data.get("id"))
    won_now = meta.get("action") == "change" and data.get("status") == "won" and prev.get("status") not in (None, "won")
    outcome = "won deal" if won_now else "no action"
    inserted = conn.execute(
        "INSERT INTO crm_events (event_id, received_on, deal_id, action, status, payload, outcome) "
        "VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s) ON CONFLICT (event_id) DO NOTHING RETURNING event_id",
        (event_id, today, deal_id, meta.get("action", ""), data.get("status"), _json(payload), outcome)).fetchone()
    if inserted is None:
        return "duplicate"
    if not won_now:
        return outcome
    w = conn.execute("SELECT parcel_id FROM web_requests WHERE deal_id = %s", (deal_id,)).fetchone()
    if not w or not w["parcel_id"]:
        conn.execute("UPDATE crm_events SET outcome = 'won deal without a matched parcel' WHERE event_id = %s", (event_id,))
        return "unmatched"
    # webhook payloads don't promise custom field values, so read the deal itself
    deal = client.get_deal(deal_id)
    price = (deal.get("custom_fields") or {}).get(client.field_keys()["sale_price"]) or {}
    price = price.get("value") if isinstance(price, dict) else price
    won = (deal.get("won_time") or data.get("won_time") or str(today))[:10]
    if not price:
        conn.execute("UPDATE crm_events SET outcome = 'won deal without a sale price' WHERE event_id = %s", (event_id,))
        return "no price"
    conn.execute("INSERT INTO sale_candidates (deal_id, parcel_id, sale_date, price, status) VALUES (%s,%s,%s,%s,'pending') "
                 "ON CONFLICT (deal_id) DO NOTHING", (deal_id, w["parcel_id"], date.fromisoformat(won), float(price)))
    return "candidate"


def confirm_candidate(conn, candidate_id: int, broker: str, on: date) -> int:
    c = conn.execute("SELECT * FROM sale_candidates WHERE candidate_id = %s", (candidate_id,)).fetchone()
    if c is None or c["status"] != "pending":
        raise ValueError("candidate not pending")
    # two deals can describe one sale (the owner asked twice); keep the sale once
    same = conn.execute("SELECT sale_id FROM sales WHERE parcel_id = %s AND abs(sale_date - %s) <= %s "
                        "AND arms_length AND duplicate_of IS NULL ORDER BY sale_id LIMIT 1",
                        (c["parcel_id"], c["sale_date"], 45)).fetchone()
    if same:
        conn.execute("UPDATE sale_candidates SET status = 'duplicate', reviewed_by = %s, reviewed_on = %s, sale_id = %s "
                     "WHERE candidate_id = %s", (broker, on, same["sale_id"], candidate_id))
        return same["sale_id"]
    sid = conn.execute(
        "INSERT INTO sales (parcel_id, sale_date, available_on, price, source, crm_deal_id, arms_length) "
        "VALUES (%s,%s,%s,%s,'crm',%s,true) RETURNING sale_id",
        (c["parcel_id"], c["sale_date"], on, c["price"], c["deal_id"])).fetchone()["sale_id"]
    conn.execute("UPDATE sale_candidates SET status = 'confirmed', reviewed_by = %s, reviewed_on = %s, sale_id = %s "
                 "WHERE candidate_id = %s", (broker, on, sid, candidate_id))
    return sid


def reject_candidate(conn, candidate_id: int, broker: str, on: date) -> None:
    conn.execute("UPDATE sale_candidates SET status = 'rejected', reviewed_by = %s, reviewed_on = %s "
                 "WHERE candidate_id = %s AND status = 'pending'", (broker, on, candidate_id))


def _json(x) -> str:
    import json
    return json.dumps(x, default=str)
