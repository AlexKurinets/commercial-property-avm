"""Comparable sales: retrieve, rank, adjust, estimate.

Retrieval is a PostGIS radius search on the same asset class over the last three years,
limited to buildings between a third and three times the subject's size. The radius widens
from 1.5 to 3 to 6 km until at least eight candidates turn up. Each candidate is then scored
by a logistic model of the odds a broker keeps it, its price per sq ft is adjusted to the
subject, and the comparable estimate is the score-weighted median of the top five.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .index import IndexSet

RADII_M = [1500, 3000, 6000]
MIN_CANDIDATES = 8
WINDOW_MONTHS = 36
SHOW, EXPLORE, USE_TOP = 8, 2, 5
GOOD_SCORE = 0.5
FEATURES = ["dist_km", "months_since", "abs_log_size", "age_diff", "far_diff", "same_submarket", "used_diff"]

# Appraiser-style starting weights (nearest sale of a similar size first), used until enough
# broker clicks exist to fit a ranker.
HAND_WEIGHTS = {"intercept": 3.0, "dist_km": -1.2, "months_since": -0.01, "abs_log_size": -1.5,
                "age_diff": -0.2, "far_diff": 0.0, "same_submarket": 0.0, "used_diff": 0.0}

CANDIDATE_SQL = """
SELECT DISTINCT ON (p.parcel_id)
       s.sale_id, s.parcel_id, s.sale_date, s.price::float AS price, p.address, p.asset_class, p.submarket_id,
       p.lot_sf, p.building_sf, p.year_built, p.zoning_far::float AS zoning_far, p.dist_station_m,
       ST_X(p.geom) AS x, ST_Y(p.geom) AS y, ST_Distance(p.geom, subj.geom) AS dist_m
FROM parcels subj
JOIN parcels p ON p.asset_class = subj.asset_class AND p.parcel_id <> subj.parcel_id
              AND ST_DWithin(p.geom, subj.geom, %(radius)s)
              AND p.building_sf BETWEEN subj.building_sf / 3.0 AND subj.building_sf * 3.0
JOIN sales s ON s.parcel_id = p.parcel_id
WHERE subj.parcel_id = %(pid)s
  AND s.arms_length AND s.duplicate_of IS NULL
  AND s.available_on <= %(known_by)s
  AND s.sale_date < %(as_of)s
  AND s.sale_date >= (%(as_of)s::date - make_interval(months => %(window)s))
ORDER BY p.parcel_id, s.sale_date DESC
"""


@dataclass
class CompResult:
    table: pd.DataFrame        # displayed candidates with score, adjusted psf, rank, exploration, used
    candidates: pd.DataFrame   # every candidate within the chosen radius, with ranker features
    comp_value: float | None
    n_good: int
    spread: float
    radius_m: int


def candidates(conn, parcel_id: str, as_of: date, known_by: date) -> tuple[pd.DataFrame, int]:
    rows = conn.execute(CANDIDATE_SQL, dict(pid=parcel_id, as_of=as_of, known_by=known_by,
                                            radius=RADII_M[-1], window=WINDOW_MONTHS)).fetchall()
    df = pd.DataFrame(rows)
    if df.empty:
        return df, RADII_M[-1]
    for r in RADII_M:
        sub = df[df["dist_m"] <= r]
        if len(sub) >= MIN_CANDIDATES:
            return sub.reset_index(drop=True), r
    return df.reset_index(drop=True), RADII_M[-1]


def _used(far_built, far_zoned):
    return np.minimum(far_built / np.maximum(far_zoned, 1e-6), 1.0)


def ranker_features(subject: pd.Series, cands: pd.DataFrame, as_of: date) -> pd.DataFrame:
    s_bsf, s_lot = float(subject["building_sf"]), float(subject["lot_sf"])
    c_bsf, c_lot = cands["building_sf"].to_numpy(float), cands["lot_sf"].to_numpy(float)
    return pd.DataFrame({
        "dist_km": cands["dist_m"].to_numpy(float) / 1000.0,
        "months_since": np.array([(as_of - d).days / 30.44 for d in cands["sale_date"]]),
        "abs_log_size": np.abs(np.log(c_bsf / s_bsf)),
        "age_diff": np.abs(cands["year_built"].to_numpy(float) - float(subject["year_built"])) / 10.0,
        "far_diff": np.abs(cands["zoning_far"].to_numpy(float) - float(subject["zoning_far"])),
        "same_submarket": (cands["submarket_id"] == subject["submarket_id"]).to_numpy(float),
        "used_diff": np.abs(_used(c_bsf / c_lot, cands["zoning_far"].to_numpy(float))
                            - _used(s_bsf / s_lot, float(subject["zoning_far"]))),
    }, index=cands.index)


def score(weights: dict, feats: pd.DataFrame) -> np.ndarray:
    z = weights["intercept"] + sum(weights[f] * feats[f].to_numpy(float) for f in FEATURES)
    return 1.0 / (1.0 + np.exp(-z))


def adjusted_log_psf(subject: pd.Series, cands: pd.DataFrame, index: IndexSet, as_of: date) -> np.ndarray:
    cls = subject["asset_class"]
    co = index.coef(cls)
    sm = co.get("submarkets", {})

    def hed(bsf, lot, far, yb, dist, when_years):
        return (co["log_bsf_c"] * (np.log(bsf) - 10.0)
                + co["age"] * np.clip(when_years - yb, 0, 60) / 10.0
                + co["log_buildable_ratio"] * np.log(np.maximum(far * lot / bsf, 1.0))
                + co["station"] * np.exp(-dist / 600.0))

    c = cands
    base = np.log(c["price"].to_numpy(float) / c["building_sf"].to_numpy(float))
    time_adj = index.by_class[cls].at(as_of) - np.array([index.by_class[cls].at(d) for d in c["sale_date"]])
    h_s = hed(float(subject["building_sf"]), float(subject["lot_sf"]), float(subject["zoning_far"]),
              float(subject["year_built"]), float(subject["dist_station_m"]), as_of.year)
    h_c = hed(c["building_sf"].to_numpy(float), c["lot_sf"].to_numpy(float), c["zoning_far"].to_numpy(float),
              c["year_built"].to_numpy(float), c["dist_station_m"].to_numpy(float),
              np.array([d.year for d in c["sale_date"]]))
    sub_adj = sm.get(subject["submarket_id"], 0.0) - np.array([sm.get(x, 0.0) for x in c["submarket_id"]])
    return base + time_adj + (h_s - h_c) + sub_adj


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    o = np.argsort(values)
    v, w = values[o], weights[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def estimate(conn, subject: pd.Series, as_of: date, known_by: date, index: IndexSet, weights: dict,
             rng: np.random.Generator | None = None) -> CompResult:
    cands, radius = candidates(conn, subject["parcel_id"], as_of, known_by)
    if cands.empty:
        return CompResult(pd.DataFrame(), cands, None, 0, 0.25, radius)
    feats = ranker_features(subject, cands, as_of)
    cands = pd.concat([cands, feats], axis=1)
    cands["score"] = score(weights, feats)
    cands["adj_log_psf"] = adjusted_log_psf(subject, cands, index, as_of)
    cands["adjusted_psf"] = np.exp(cands["adj_log_psf"])
    cands = cands.sort_values(["score", "sale_id"], ascending=[False, True]).reset_index(drop=True)
    cands["rank"] = np.arange(1, len(cands) + 1)
    shown = cands.head(SHOW).assign(exploration=False)
    rest = cands.iloc[SHOW:]
    if len(rest) and rng is not None:
        pick = rng.choice(len(rest), min(EXPLORE, len(rest)), replace=False)
        shown = pd.concat([shown, rest.iloc[sorted(pick)].assign(exploration=True)])
    top = cands.head(USE_TOP)
    good = top[top["score"] >= GOOD_SCORE]
    n_good = int(len(good))
    use = good if n_good >= 3 else top
    comp_log = weighted_median(use["adj_log_psf"].to_numpy(), use["score"].to_numpy())
    comp_value = float(np.exp(comp_log) * float(subject["building_sf"]))
    if n_good >= 2:
        dev = np.abs(good["adj_log_psf"].to_numpy() - comp_log)
        spread = float(weighted_median(dev, good["score"].to_numpy()))
    else:
        spread = 0.25
    shown = shown.assign(used=shown["sale_id"].isin(use["sale_id"]))
    return CompResult(shown.reset_index(drop=True), cands, comp_value, n_good, spread, radius)
