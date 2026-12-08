"""Load parcels and rolls, and ingest deed batches: batch check, arm's-length rules, dedupe."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import cleaning
from .db import copy_rows
from .features import Snapshot
from .synth import World

DEDUPE_DAYS = 45
DEED_COLS = ["record_id", "batch_id", "feed", "parcel_id", "sale_date", "recorded_date", "price", "deed_type",
             "buyer", "seller", "remarks"]


def load_static(conn, world: World) -> None:
    copy_rows(conn, "submarkets", ["submarket_id", "metro", "name", "code"],
              world.submarkets[["submarket_id", "metro", "name", "code"]].itertuples(index=False))
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO stations (station_id, metro, name, geom) VALUES (%s,%s,%s,ST_SetSRID(ST_MakePoint(%s,%s),0))",
                        [(r.station_id, r.metro, r.name, float(r.x), float(r.y)) for r in world.stations.itertuples()])
    p = world.parcels
    copy_rows(conn, "parcels", ["parcel_id", "address", "metro", "submarket_id", "asset_class", "lot_sf",
                                "building_sf", "year_built", "zoning_code", "zoning_far", "dist_station_m", "geom"],
              ((r.parcel_id, r.address, r.metro, r.submarket_id, r.asset_class, int(r.lot_sf), int(r.building_sf),
                int(r.year_built), r.zoning_code, float(r.zoning_far), int(r.dist_station_m),
                f"SRID=0;POINT({r.x} {r.y})") for r in p.itertuples()))
    a = world.assessments
    copy_rows(conn, "assessments", ["parcel_id", "roll_year", "valuation_date", "published_on", "assessed_value"],
              ((r.parcel_id, int(r.roll_year), r.valuation_date, r.published_on, float(r.assessed_value))
               for r in a.itertuples()))
    conn.execute("ANALYZE parcels; ANALYZE assessments")


def ingest_batch(conn, snap: Snapshot, batch: pd.DataFrame, batch_id: str, feed: str, month: date,
                 available_on: date | None = None) -> dict:
    """Check, classify and load one feed batch. Returns a summary row."""
    if batch.empty:
        conn.execute("INSERT INTO ingest_batches (batch_id, feed, month, rows, status, reason) VALUES (%s,%s,%s,0,'loaded',%s)",
                     (batch_id, feed, month, "empty batch"))
        return dict(batch_id=batch_id, status="loaded", rows=0, arms_length=0)
    ok, why = cleaning.check_batch(batch)
    if not ok:
        conn.execute("INSERT INTO ingest_batches (batch_id, feed, month, rows, status, reason) VALUES (%s,%s,%s,%s,%s,%s)",
                     (batch_id, feed, month, len(batch), "quarantined", why))
        return dict(batch_id=batch_id, status="quarantined", rows=len(batch), reason=why)
    b = batch.copy()
    b["batch_id"] = batch_id
    b["feed"] = feed
    copy_rows(conn, "deed_records", DEED_COLS,
              ((r.record_id, r.batch_id, r.feed, r.parcel_id, r.sale_date, r.recorded_date, float(r.price),
                r.deed_type, r.buyer, r.seller, r.remarks or "") for r in b[DEED_COLS].itertuples(index=False)))
    roll = snap.assessment_known_at(b["parcel_id"], b["sale_date"])
    dates = sorted(set(b["sale_date"]))
    earlier = {(r["buyer"], r["sale_date"]) for r in conn.execute(
        "SELECT DISTINCT buyer, sale_date FROM deed_records WHERE batch_id <> %s AND sale_date = ANY(%s)",
        (batch_id, dates))}
    cl = cleaning.classify(b, roll["assessed_value"].set_axis(b.index), earlier)
    # portfolios split across batches: flag the earlier halves too
    pairs = [(bu, d) for bu, d, why_ in zip(cl["buyer"], cl["sale_date"], cl["exclusion_reason"]) if why_ == "portfolio sale"]
    if pairs:
        conn.execute(
            "UPDATE sales s SET arms_length = false, exclusion_reason = 'portfolio sale' FROM deed_records d "
            "WHERE s.record_id = d.record_id AND s.arms_length AND d.batch_id <> %s "
            "AND (d.buyer, d.sale_date) IN (SELECT * FROM unnest(%s::text[], %s::date[]))",
            (batch_id, [p[0] for p in pairs], [p[1] for p in pairs]))
    # a sale a broker already confirmed from Pipedrive arrives again from the county later
    crm = pd.DataFrame(conn.execute(
        "SELECT sale_id, parcel_id, sale_date FROM sales WHERE source = 'crm' AND parcel_id = ANY(%s)",
        (list(cl["parcel_id"].unique()),)).fetchall())
    dup_of = [None] * len(cl)
    if len(crm):
        for k, r in enumerate(cl.itertuples()):
            m = crm[(crm["parcel_id"] == r.parcel_id)
                    & (crm["sale_date"].map(lambda d: abs((d - r.sale_date).days)) <= DEDUPE_DAYS)]
            if len(m):
                dup_of[k] = int(m["sale_id"].iloc[0])
    cl["duplicate_of"] = dup_of
    is_dup = cl["duplicate_of"].notna()
    cl.loc[is_dup, "exclusion_reason"] = "duplicate of broker-confirmed sale"
    cl.loc[is_dup, "arms_length"] = False
    avail = available_on
    copy_rows(conn, "sales", ["parcel_id", "sale_date", "available_on", "price", "source", "record_id",
                              "arms_length", "exclusion_reason", "duplicate_of"],
              ((r.parcel_id, r.sale_date, avail or r.recorded_date, float(r.price), "deed", r.record_id,
                bool(r.arms_length), r.exclusion_reason, None if pd.isna(r.duplicate_of) else int(r.duplicate_of))
               for r in cl.itertuples()))
    conn.execute("INSERT INTO ingest_batches (batch_id, feed, month, rows, status, reason) VALUES (%s,%s,%s,%s,%s,%s)",
                 (batch_id, feed, month, len(b), "loaded",
                  f"{int(cl['arms_length'].sum())} arm's-length, {int((~cl['arms_length']).sum())} excluded"))
    return dict(batch_id=batch_id, status="loaded", rows=len(b), arms_length=int(cl["arms_length"].sum()))


def sales_frame(conn, known_by: date, since: date | None = None) -> pd.DataFrame:
    """Arm's-length sales known by a date, joined to parcel characteristics."""
    q = ("SELECT s.sale_id, s.parcel_id, s.sale_date, s.available_on, s.price::float AS price, s.source, "
         "p.asset_class, p.submarket_id, p.lot_sf, p.building_sf, p.year_built, p.zoning_far::float AS zoning_far, "
         "p.dist_station_m FROM sales s JOIN parcels p USING (parcel_id) "
         "WHERE s.arms_length AND s.duplicate_of IS NULL AND s.available_on <= %s")
    args = [known_by]
    if since is not None:
        q += " AND s.available_on >= %s"
        args.append(since)
    return pd.DataFrame(conn.execute(q + " ORDER BY s.sale_date, s.sale_id", args).fetchall())


def next_day(d: date) -> date:
    return d + timedelta(days=1)
