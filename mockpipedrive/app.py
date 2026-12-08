"""A small stand-in for the Pipedrive endpoints the AVM uses.

It keeps state in memory, checks the x-api-token header, returns Pipedrive-shaped bodies
({"success": true, "data": ...}), and when a deal changes it delivers a v2 webhook (meta, data,
previous) with basic auth to every subscription. It is a test double, not a Pipedrive clone.
"""
from __future__ import annotations

import hashlib
import itertools
import os
import threading
from datetime import datetime, timezone

import httpx
from fastapi import Body, FastAPI, Header, HTTPException, Request

TOKEN = os.environ.get("PIPEDRIVE_MOCK_TOKEN", "dev-pipedrive-token")
FIELDS = ["AVM value", "AVM range low", "AVM range high", "AVM shown to owner", "AVM model", "Parcel ID",
          "Sale price", "Website request ID"]


def _key(name: str) -> str:
    return hashlib.sha1(name.encode()).hexdigest()  # 40 hex characters, like Pipedrive's field keys


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        self.events = itertools.count(1)
        self.persons: dict[int, dict] = {}
        self.orgs: dict[int, dict] = {}
        self.deals: dict[int, dict] = {}
        self.notes: dict[int, dict] = {}
        self.webhooks: dict[int, dict] = {}
        self.deliveries: list[dict] = []
        self.fail_next = 0  # tests set this to make the next N writes return 503


def deliver_http(hook: dict, payload: dict) -> int:
    r = httpx.post(hook["subscription_url"], json=payload, timeout=10.0,
                   auth=(hook.get("http_auth_user") or "", hook.get("http_auth_password") or ""))
    return r.status_code


app = FastAPI(title="Pipedrive mock")
app.state.s = State()
app.state.deliver = deliver_http


def _auth(token: str | None):
    if token != TOKEN:
        raise HTTPException(401, detail={"success": False, "error": "unauthorized access"})


def _maybe_fail(s: State):
    if s.fail_next > 0:
        s.fail_next -= 1
        raise HTTPException(503, detail={"success": False, "error": "service unavailable"})


def ok(data):
    return {"success": True, "data": data}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@app.get("/health")
def health():
    s = app.state.s
    return {"status": "ok", "deals": len(s.deals), "persons": len(s.persons), "webhooks": len(s.webhooks)}


@app.get("/v1/dealFields")
def deal_fields(x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return ok([{"id": i + 100, "key": _key(n), "name": n, "field_type": "varchar"} for i, n in enumerate(FIELDS)])


def _search(store: dict, term: str, getter) -> dict:
    items = [{"result_score": 1.0, "item": {"id": k, **v}} for k, v in store.items() if term in getter(v)]
    return ok({"items": items[:10]})


@app.get("/api/v2/persons/search")
def search_persons(term: str, x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _search(app.state.s.persons, term.lower(), lambda p: [e["value"].lower() for e in p.get("emails", [])])


@app.get("/api/v2/organizations/search")
def search_orgs(term: str, x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _search(app.state.s.orgs, term, lambda o: [o["name"]])


@app.get("/api/v2/deals/search")
def search_deals(term: str, x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _search(app.state.s.deals, term, lambda d: [str(v) for v in d.get("custom_fields", {}).values()])


def _create(store_name: str, body: dict) -> dict:
    s = app.state.s
    with s.lock:
        _maybe_fail(s)
        i = next(s.ids)
        rec = dict(body, id=i, add_time=now(), update_time=now())
        getattr(s, store_name)[i] = rec
    return ok(rec)


@app.post("/api/v2/persons")
def create_person(body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _create("persons", body)


@app.post("/api/v2/organizations")
def create_org(body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _create("orgs", body)


@app.post("/api/v2/deals")
def create_deal(body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _create("deals", dict(body, status="open", stage_id=body.get("stage_id", 1), pipeline_id=body.get("pipeline_id", 1)))


@app.get("/api/v2/deals")
def list_deals(x_api_token: str | None = Header(default=None), limit: int = 100):
    _auth(x_api_token)
    return ok(list(app.state.s.deals.values())[-limit:])


@app.get("/api/v2/deals/{deal_id}")
def get_deal(deal_id: int, x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    d = app.state.s.deals.get(deal_id)
    if d is None:
        raise HTTPException(404, detail={"success": False, "error": "deal not found"})
    return ok(d)


@app.patch("/api/v2/deals/{deal_id}")
def update_deal(deal_id: int, body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    s = app.state.s
    with s.lock:
        d = s.deals.get(deal_id)
        if d is None:
            raise HTTPException(404, detail={"success": False, "error": "deal not found"})
        previous = {k: d.get(k) for k in body if k != "custom_fields"}
        cf = dict(d.get("custom_fields", {}))
        cf.update(body.get("custom_fields", {}))
        d.update({k: v for k, v in body.items() if k != "custom_fields"})
        d["custom_fields"] = cf
        d["update_time"] = now()
        snapshot = dict(d)
        hooks = [h for h in s.webhooks.values() if h["event_object"] in ("deal", "*") and h["event_action"] in ("change", "*")]
        eid = next(s.events)
    for h in hooks:
        # like Pipedrive, the v2 payload carries the object's state; this mock leaves custom
        # field values out so the receiver has to fetch the deal, as the real guide advises
        payload = {"meta": {"action": "change", "entity": "deal", "entity_id": str(deal_id), "id": f"evt-{eid}",
                            "version": "2.0", "webhook_id": str(h["id"]), "timestamp": now(), "attempt": 1,
                            "change_source": "app", "is_bulk_edit": False},
                   "data": {k: v for k, v in snapshot.items() if k != "custom_fields"},
                   "previous": previous}
        status = app.state.deliver(h, payload)
        s.deliveries.append({"webhook_id": h["id"], "event": payload["meta"]["id"], "status": status})
    return ok(snapshot)


@app.post("/v1/notes")
def create_note(body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return _create("notes", body)


@app.get("/v1/notes")
def list_notes(deal_id: int, x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    return ok([n for n in app.state.s.notes.values() if n.get("deal_id") == deal_id])


@app.post("/v1/webhooks")
def create_webhook(body: dict = Body(...), x_api_token: str | None = Header(default=None)):
    _auth(x_api_token)
    s = app.state.s
    for h in s.webhooks.values():  # one subscription per URL is enough for the demo
        if h["subscription_url"] == body["subscription_url"]:
            return ok(h)
    return _create("webhooks", dict(body, version=body.get("version", "2.0")))


@app.post("/mock/fail-next")
def fail_next(request: Request, n: int = 1):
    app.state.s.fail_next = n
    return ok({"fail_next": n})
