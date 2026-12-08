"""HTTP API: the brokers' workbench endpoints, the website widget endpoint and the Pipedrive webhook."""
from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import date
from pathlib import Path

import numpy as np
from fastapi import BackgroundTasks, Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import crm, db
from .config import settings
from .features import Snapshot
from .pipedrive import PipedriveClient
from .valuation import Engine

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
if not WEB_DIR.exists():
    WEB_DIR = Path("/app/web")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

app = FastAPI(title="Commercial property AVM", version="1.0")
S = settings()
app.add_middleware(CORSMiddleware, allow_origins=list(S.allowed_origins), allow_methods=["GET", "POST"],
                   allow_headers=["content-type"], max_age=600)
basic = HTTPBasic()


class _Live:
    """The live engine, reloaded when a new model, index, ranker or calibration lands."""

    def __init__(self):
        self.lock = threading.Lock()
        self.engine: Engine | None = None
        self.key = None
        self.snap: Snapshot | None = None

    def get(self, conn) -> Engine | None:
        k = conn.execute(
            "SELECT (SELECT max(model_id) FILTER (WHERE status = 'champion') FROM models) AS m, "
            "(SELECT max(fit_id) FROM index_fits) AS i, (SELECT max(ranker_id) FROM rankers) AS r, "
            "(SELECT max(calibration_id) FROM calibrations) AS c").fetchone()
        key = (k["m"], k["i"], k["r"], k["c"])
        if key[0] is None:
            return None
        with self.lock:
            if key != self.key:
                if self.snap is None:
                    self.snap = Snapshot.load(conn)
                self.engine = Engine.load_live(conn, self.snap)
                self.key = key
            return self.engine


LIVE = _Live()


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> float | None:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return 60 - (now - q[0])
            q.append(now)
            return None


LIMITER = RateLimiter(S.rate_limit_per_minute)


def get_conn():
    conn = db.connect()
    try:
        yield conn
    finally:
        conn.close()


def broker(x_api_key: str | None = Header(default=None)) -> None:
    if not x_api_key or not secrets.compare_digest(x_api_key, S.broker_api_key):
        raise HTTPException(401, "missing or wrong X-Api-Key")


def pipedrive_client() -> PipedriveClient:
    return PipedriveClient(S.pipedrive_base_url, S.pipedrive_api_token)


def engine_or_503(conn) -> Engine:
    e = LIVE.get(conn)
    if e is None:
        raise HTTPException(503, "no live model yet; run the seed")
    return e


# --- health ------------------------------------------------------------------------------
@app.get("/health")
def health(conn=Depends(get_conn)):
    r = conn.execute("SELECT name, trained_through FROM models WHERE status = 'champion' "
                     "ORDER BY promoted_on DESC NULLS LAST LIMIT 1").fetchone() if _has_tables(conn) else None
    return {"status": "ok", "today": str(S.today), "live_model": r["name"] if r else None}


def _has_tables(conn) -> bool:
    return conn.execute("SELECT to_regclass('public.models') IS NOT NULL AS ok").fetchone()["ok"]


# --- brokers' workbench -------------------------------------------------------------------
class ValuationIn(BaseModel):
    parcel_id: str
    as_of: date | None = None


def valuation_json(conn, vid: int) -> dict:
    v = conn.execute("SELECT v.*, m.name AS model_name, p.address, p.asset_class, p.building_sf, p.lot_sf, "
                     "p.year_built, p.zoning_code, p.zoning_far::float AS zoning_far, p.submarket_id "
                     "FROM valuations v JOIN models m USING (model_id) JOIN parcels p USING (parcel_id) "
                     "WHERE valuation_id = %s", (vid,)).fetchone()
    if v is None:
        raise HTTPException(404, "valuation not found")
    comps = conn.execute(
        "SELECT vc.sale_id, vc.rank, vc.score, vc.adjusted_psf, vc.dist_m, vc.exploration, vc.used, s.sale_date, "
        "s.price::float AS price, p.address, p.building_sf, p.year_built, p.submarket_id, "
        "ST_X(p.geom) AS x, ST_Y(p.geom) AS y, f.kept "
        "FROM valuation_comps vc JOIN sales s USING (sale_id) JOIN parcels p ON p.parcel_id = s.parcel_id "
        "LEFT JOIN comp_feedback f ON f.valuation_id = vc.valuation_id AND f.sale_id = vc.sale_id "
        "WHERE vc.valuation_id = %s ORDER BY vc.exploration, vc.rank", (vid,)).fetchall()
    out = {k: v[k] for k in ["valuation_id", "parcel_id", "address", "asset_class", "building_sf", "lot_sf",
                             "year_built", "zoning_code", "zoning_far", "submarket_id", "as_of", "channel",
                             "model_name", "model_value", "comp_value", "w_model", "value", "low", "high",
                             "n_good_comps", "published", "reason"]}
    out["comps"] = [dict(c, price_psf=c["price"] / c["building_sf"]) for c in comps]
    return out


@app.get("/v1/parcels", dependencies=[Depends(broker)])
def search_parcels(q: str = "", limit: int = 20, conn=Depends(get_conn)):
    rows = conn.execute("SELECT parcel_id, address, asset_class, building_sf FROM parcels WHERE address ILIKE %s "
                        "ORDER BY address LIMIT %s", (f"%{q}%", min(limit, 100))).fetchall()
    return {"items": rows}


@app.post("/v1/valuations", dependencies=[Depends(broker)])
def create_valuation(body: ValuationIn, conn=Depends(get_conn)):
    e = engine_or_503(conn)
    if body.parcel_id not in e.snap.parcels.index:
        raise HTTPException(404, "unknown parcel")
    as_of = body.as_of or S.today
    if as_of > S.today:
        raise HTTPException(422, "as_of cannot be after today")
    rng = np.random.default_rng(int(hashlib.sha256(f"{body.parcel_id}|{as_of}".encode()).hexdigest()[:8], 16))
    v = e.value(conn, body.parcel_id, as_of, S.today, rng)
    vid = e.record(conn, v, "workbench")
    return valuation_json(conn, vid)


@app.get("/v1/valuations/{vid}", dependencies=[Depends(broker)])
def get_valuation(vid: int, conn=Depends(get_conn)):
    return valuation_json(conn, vid)


class FeedbackItem(BaseModel):
    sale_id: int
    kept: bool


class FeedbackIn(BaseModel):
    broker: str = Field(min_length=1, max_length=40)
    items: list[FeedbackItem]


@app.post("/v1/valuations/{vid}/feedback", dependencies=[Depends(broker)])
def feedback(vid: int, body: FeedbackIn, conn=Depends(get_conn)):
    shown = {r["sale_id"] for r in conn.execute("SELECT sale_id FROM valuation_comps WHERE valuation_id = %s", (vid,))}
    bad = [i.sale_id for i in body.items if i.sale_id not in shown]
    if bad:
        raise HTTPException(422, f"sales not shown on this valuation: {bad}")
    for i in body.items:
        conn.execute("INSERT INTO comp_feedback (valuation_id, sale_id, kept, broker, created_on) VALUES (%s,%s,%s,%s,%s) "
                     "ON CONFLICT (valuation_id, sale_id) DO UPDATE SET kept = EXCLUDED.kept, broker = EXCLUDED.broker",
                     (vid, i.sale_id, i.kept, body.broker, S.today))
    return {"saved": len(body.items)}


class Review(BaseModel):
    broker: str = Field(min_length=1, max_length=40)


@app.get("/v1/sale-candidates", dependencies=[Depends(broker)])
def list_candidates(status: str = "pending", conn=Depends(get_conn)):
    return {"items": conn.execute(
        "SELECT c.*, p.address FROM sale_candidates c JOIN parcels p USING (parcel_id) WHERE status = %s "
        "ORDER BY sale_date DESC LIMIT 200", (status,)).fetchall()}


@app.post("/v1/sale-candidates/{cid}/confirm", dependencies=[Depends(broker)])
def confirm(cid: int, body: Review, conn=Depends(get_conn)):
    try:
        return {"sale_id": crm.confirm_candidate(conn, cid, body.broker, S.today)}
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post("/v1/sale-candidates/{cid}/reject", dependencies=[Depends(broker)])
def reject(cid: int, body: Review, conn=Depends(get_conn)):
    crm.reject_candidate(conn, cid, body.broker, S.today)
    return {"status": "rejected"}


# --- website widget -----------------------------------------------------------------------
class EstimateIn(BaseModel):
    request_id: str
    contact_name: str = Field(min_length=1, max_length=120)
    email: str = Field(max_length=200)
    phone: str = Field(default="", max_length=40)
    company: str = Field(default="", max_length=120)
    address: str = Field(min_length=3, max_length=200)


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _sync_later(request_id: str) -> None:
    conn = db.connect()
    try:
        crm.sync_request(conn, pipedrive_client(), request_id)
    finally:
        conn.close()


@app.post("/public/estimate")
def public_estimate(body: EstimateIn, request: Request, background: BackgroundTasks, conn=Depends(get_conn)):
    wait = LIMITER.check(_client_key(request))
    if wait is not None:
        raise HTTPException(429, "too many requests", headers={"Retry-After": str(int(wait) + 1)})
    try:
        uuid.UUID(body.request_id)
    except ValueError:
        raise HTTPException(422, "request_id must be a UUID")
    if not EMAIL_RE.match(body.email):
        raise HTTPException(422, "email looks invalid")
    e = LIVE.get(conn)
    out = crm.handle_web_request(conn, e, body.model_dump(), S.today, S.today, client=None,
                                 rng=np.random.default_rng(uuid.UUID(body.request_id).int % 2 ** 32))
    if not out.get("duplicate"):
        background.add_task(_sync_later, body.request_id)
    out.pop("duplicate", None)
    return out


@app.get("/public/address-suggest")
def address_suggest(q: str, conn=Depends(get_conn)):
    if len(q.strip()) < 3:
        return {"items": []}
    rows = conn.execute("SELECT address FROM parcels WHERE address ILIKE %s ORDER BY address LIMIT 8",
                        (f"{q.strip()}%",)).fetchall()
    return {"items": [r["address"] for r in rows]}


# --- Pipedrive webhook --------------------------------------------------------------------
@app.post("/webhooks/pipedrive")
def pipedrive_webhook(payload: dict = Body(...), creds: HTTPBasicCredentials = Depends(basic)):
    if not (secrets.compare_digest(creds.username, S.webhook_user)
            and secrets.compare_digest(creds.password, S.webhook_password)):
        raise HTTPException(401, "bad credentials", headers={"WWW-Authenticate": "Basic"})
    conn = db.connect()
    try:
        result = crm.handle_pipedrive_webhook(conn, pipedrive_client(), payload, S.today)
    finally:
        conn.close()
    return {"result": result}


app.mount("/widget", StaticFiles(directory=str(WEB_DIR), html=True), name="widget")
