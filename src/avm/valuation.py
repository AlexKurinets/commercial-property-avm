"""The valuation engine: model plus comparables, blended, with a calibrated 80% range.

Blend: log value = w * log(model) + (1 - w) * log(comps), with w per asset class set from each
estimate's median error over the last six months of out-of-sample scores.

Range: normalised split conformal. Each recent out-of-sample error is divided by that
property's difficulty, sqrt(0.08^2 + comp spread^2), where comp spread is how much its
comparables disagree. The 10th and 90th percentiles of those scaled errors, per asset class,
multiplied back by the new property's difficulty, give its range. A property whose comps
agree gets a narrower range than one whose comps are scattered.

Publish rule: the website shows a range only with at least three good comparables and a range
no wider than plus or minus 25%.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import json

import numpy as np
import pandas as pd

from . import comps as C
from . import index as I
from . import model as M
from . import ranker as R
from .features import Snapshot
from .synth import CLASSES

SPREAD_FLOOR = 0.08
BLEND_WINDOW_MONTHS = 6
CONFORMAL_WINDOW_MONTHS = 12
PUBLISH_MIN_GOOD = 3
PUBLISH_MAX_UP, PUBLISH_MAX_DOWN = 1.25, 0.75
W_BOUNDS = (0.2, 0.9)


@dataclass
class Calibration:
    w_model: float = 0.6
    q_low: float = -1.28
    q_high: float = 1.28
    n_scores: int = 0
    calibration_id: int | None = None


@dataclass
class Valuation:
    parcel_id: str
    as_of: date
    model_value: float
    comp_value: float | None
    w_model: float
    value: float
    low: float
    high: float
    n_good: int
    spread: float
    published: bool
    reason: str
    comps: C.CompResult
    valuation_id: int | None = None


def difficulty(spread):
    return np.sqrt(SPREAD_FLOOR ** 2 + np.asarray(spread, dtype=float) ** 2)


def publish_decision(n_good: int, value: float, low: float, high: float) -> tuple[bool, str]:
    if n_good < PUBLISH_MIN_GOOD:
        return False, f"fewer than {PUBLISH_MIN_GOOD} good comparables"
    if high > PUBLISH_MAX_UP * value or low < PUBLISH_MAX_DOWN * value:
        return False, "range wider than plus or minus 25%"
    return True, "range published"


@dataclass
class Engine:
    snap: Snapshot
    model: M.TrainedModel
    index: I.IndexSet
    ranker_id: int
    ranker_weights: dict
    calib: dict[str, Calibration] = field(default_factory=lambda: {c: Calibration() for c in CLASSES})

    @classmethod
    def load_live(cls, conn, snap: Snapshot | None = None) -> "Engine":
        snap = snap or Snapshot.load(conn)
        rid, w = R.load_latest(conn)
        return cls(snap, M.load(conn), I.load(conn), rid, w, load_calibration(conn))

    def value_many(self, conn, parcel_ids, as_ofs, known_by: date, rng=None,
                   model_values: np.ndarray | None = None) -> list[Valuation]:
        parcel_ids, as_ofs = list(parcel_ids), list(as_ofs)
        if model_values is None:
            model_values = M.value(self.model, self.snap, parcel_ids, as_ofs, self.index)
        out = []
        for pid, as_of, mv in zip(parcel_ids, as_ofs, model_values):
            subj = self.snap.parcels.loc[pid]
            cr = C.estimate(conn, subj, as_of, known_by, self.index, self.ranker_weights, rng)
            cal = self.calib[subj["asset_class"]]
            if cr.comp_value is None or cr.n_good < PUBLISH_MIN_GOOD:
                w = 1.0
                lv = np.log(mv)
            else:
                w = cal.w_model
                lv = w * np.log(mv) + (1 - w) * np.log(cr.comp_value)
            v = float(np.exp(lv))
            d = float(difficulty(cr.spread))
            low, high = v * float(np.exp(cal.q_low * d)), v * float(np.exp(cal.q_high * d))
            ok, why = publish_decision(cr.n_good, v, low, high)
            out.append(Valuation(pid, as_of, float(mv), cr.comp_value, float(w), v, low, high, cr.n_good,
                                 float(cr.spread), ok, why, cr))
        return out

    def value(self, conn, parcel_id: str, as_of: date, known_by: date, rng=None) -> Valuation:
        return self.value_many(conn, [parcel_id], [as_of], known_by, rng)[0]

    def record(self, conn, v: Valuation, channel: str) -> int:
        cls = self.snap.parcels.loc[v.parcel_id, "asset_class"]
        row = conn.execute(
            "INSERT INTO valuations (parcel_id, as_of, channel, model_id, ranker_id, index_fit_id, calibration_id, "
            "model_value, comp_value, w_model, value, low, high, n_good_comps, spread, published, reason) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING valuation_id",
            (v.parcel_id, v.as_of, channel, self.model.model_id, self.ranker_id, self.index.fit_ids.get(cls),
             self.calib[cls].calibration_id, v.model_value, v.comp_value, v.w_model, v.value, v.low, v.high,
             v.n_good, v.spread, v.published, v.reason)).fetchone()
        vid = row["valuation_id"]
        t = v.comps.table
        if len(t):
            with conn.cursor() as cur:
                with cur.copy("COPY valuation_comps (valuation_id, sale_id, rank, score, adjusted_psf, dist_m, "
                              "exploration, used, features) FROM STDIN") as cp:
                    for r in t.itertuples():
                        cp.write_row((vid, int(r.sale_id), int(r.rank), float(r.score), float(r.adjusted_psf),
                                      float(r.dist_m), bool(r.exploration), bool(r.used),
                                      json.dumps({f: float(getattr(r, f)) for f in C.FEATURES})))
        v.valuation_id = vid
        return vid


def calibrate(scores: pd.DataFrame, as_of: date) -> dict[str, Calibration]:
    """Blend weights and conformal quantiles per class from out-of-sample scores before as_of."""
    out = {}
    pooled = scores[scores["month"] >= _months_back(as_of, CONFORMAL_WINDOW_MONTHS)] if len(scores) else scores
    pooled_q = None
    if len(pooled) >= 40:
        zp = np.log(pooled["actual"] / pooled["value"]) / difficulty(pooled["spread"])
        pooled_q = (float(np.quantile(zp, 0.10)), float(np.quantile(zp, 0.90)))
    for c in CLASSES:
        s = scores[scores["asset_class"] == c] if len(scores) else scores
        cal = Calibration()
        if pooled_q:  # thin classes fall back to the quantiles of all classes together
            cal.q_low, cal.q_high = pooled_q
        recent = s[s["month"] >= _months_back(as_of, BLEND_WINDOW_MONTHS)]
        both = recent[(recent["n_good_comps"] >= PUBLISH_MIN_GOOD) & recent["comp_value"].notna()]
        if len(both) >= 30:
            em = np.median(np.abs(np.log(both["actual"] / both["model_value"])))
            ec = np.median(np.abs(np.log(both["actual"] / both["comp_value"].astype(float))))
            w = (1 / em ** 2) / (1 / em ** 2 + 1 / ec ** 2)
            cal.w_model = float(np.clip(w, *W_BOUNDS))
        win = s[s["month"] >= _months_back(as_of, CONFORMAL_WINDOW_MONTHS)]
        if len(win) >= 40:
            z = np.log(win["actual"] / win["value"]) / difficulty(win["spread"])
            cal.q_low, cal.q_high = float(np.quantile(z, 0.10)), float(np.quantile(z, 0.90))
        cal.n_scores = int(len(win))
        out[c] = cal
    return out


def _months_back(d: date, n: int) -> date:
    y, m = d.year, d.month - n
    while m <= 0:
        y, m = y - 1, m + 12
    return date(y, m, 1)


def save_calibration(conn, cal: dict[str, Calibration], as_of: date, role: str = "live") -> None:
    for c, k in cal.items():
        r = conn.execute(
            "INSERT INTO calibrations (as_of, asset_class, role, w_model, q_low, q_high, n_scores) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (as_of, asset_class, role) DO UPDATE SET "
            "w_model = EXCLUDED.w_model, q_low = EXCLUDED.q_low, q_high = EXCLUDED.q_high, "
            "n_scores = EXCLUDED.n_scores RETURNING calibration_id",
            (as_of, c, role, k.w_model, k.q_low, k.q_high, k.n_scores)).fetchone()
        k.calibration_id = r["calibration_id"]


def load_calibration(conn, role: str = "live") -> dict[str, Calibration]:
    out = {c: Calibration() for c in CLASSES}
    for r in conn.execute("SELECT DISTINCT ON (asset_class) * FROM calibrations WHERE role = %s "
                          "ORDER BY asset_class, as_of DESC", (role,)):
        out[r["asset_class"]] = Calibration(r["w_model"], r["q_low"], r["q_high"], r["n_scores"], r["calibration_id"])
    return out


def month_end(m: date) -> date:
    nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return nxt - timedelta(days=1)
