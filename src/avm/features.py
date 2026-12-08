"""Model features, built only from what was known on the valuation date.

The assessment roll is the trap. A roll published after a sale was set by an assessor who had
already seen that sale, so joining the latest roll by parcel leaks the answer into the
features. assessment_known_at() picks the latest roll published on or before the date, and
build() refuses to return a row whose inputs are dated after it unless the caller asks for
the leaky join explicitly (the backtest ablation is the only caller that does).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .index import IndexSet
from .synth import CLASSES, month_start

CLASS_CODE = {c: k for k, c in enumerate(CLASSES)}

FULL = ["class_code", "submarket_code", "log_bsf", "log_lot", "age", "zoning_far", "built_far",
        "log_buildable_ratio", "log_buildable_sf", "dist_station_km", "x_km", "y_km", "log_assessed_psf_adj",
        "assess_age_months"]
LAND_TERMS = ["log_lot", "zoning_far", "built_far", "log_buildable_ratio", "log_buildable_sf"]
FEATURE_SETS = {"full": FULL, "building_only": [f for f in FULL if f not in LAND_TERMS]}
CATEGORICAL = ["class_code", "submarket_code"]


class LookaheadError(AssertionError):
    pass


@dataclass
class Snapshot:
    parcels: pd.DataFrame       # indexed by parcel_id
    assessments: pd.DataFrame   # parcel_id, roll_year, valuation_date, published_on, assessed_value
    submarket_codes: dict[str, int]

    def __post_init__(self):
        self._rolls = self.assessments.set_index(["parcel_id", "roll_year"]).sort_index()
        self._years = sorted(int(y) for y in self.assessments["roll_year"].unique())
        # rolls are published on 1 January each year; the code below relies on that
        assert all(pd.Timestamp(p).month == 1 and pd.Timestamp(p).day == 1 for p in self.assessments["published_on"].unique())

    @classmethod
    def load(cls, conn) -> "Snapshot":
        p = pd.DataFrame(conn.execute(
            "SELECT parcel_id, address, metro, submarket_id, asset_class, lot_sf, building_sf, year_built, "
            "zoning_code, zoning_far::float AS zoning_far, dist_station_m, ST_X(geom) AS x, ST_Y(geom) AS y "
            "FROM parcels").fetchall()).set_index("parcel_id", drop=False)
        a = pd.DataFrame(conn.execute(
            "SELECT parcel_id, roll_year, valuation_date, published_on, assessed_value::float AS assessed_value "
            "FROM assessments").fetchall())
        codes = {r["submarket_id"]: r["code"] for r in conn.execute("SELECT submarket_id, code FROM submarkets")}
        return cls(p, a, codes)

    def assessment_known_at(self, parcel_ids, dates, leaky: bool = False) -> pd.DataFrame:
        """Latest roll published on or before each date; with leaky=True, the first roll after it."""
        yr = np.array([d.year for d in dates]) + (1 if leaky else 0)
        ry = np.clip(yr, self._years[0], self._years[-1])
        key = pd.MultiIndex.from_arrays([list(parcel_ids), ry], names=["parcel_id", "roll_year"])
        return self._rolls.reindex(key).reset_index()


def build(snap: Snapshot, parcel_ids, dates, index: IndexSet, feature_set: str = "full",
          leaky: bool = False) -> pd.DataFrame:
    parcel_ids, dates = list(parcel_ids), list(dates)
    p = snap.parcels.loc[parcel_ids].reset_index(drop=True)
    roll = snap.assessment_known_at(parcel_ids, dates, leaky=leaky)
    if not leaky:
        late = [pd.notna(pb) and pb > d for pb, d in zip(roll["published_on"], dates)]
        if any(late):
            raise LookaheadError(f"{sum(late)} rows use an assessment published after the valuation date")
    bsf = p["building_sf"].to_numpy(float)
    lot = p["lot_sf"].to_numpy(float)
    far = p["zoning_far"].to_numpy(float)
    years = np.array([d.year for d in dates])
    buildable = far * lot
    vmonths = [month_start(v) if pd.notna(v) else month_start(d) for v, d in zip(roll["valuation_date"], dates)]
    roll_idx = index.at(p["asset_class"], vmonths)
    X = pd.DataFrame({
        "class_code": p["asset_class"].map(CLASS_CODE).to_numpy(),
        "submarket_code": p["submarket_id"].map(snap.submarket_codes).to_numpy(),
        "log_bsf": np.log(bsf),
        "log_lot": np.log(lot),
        "age": np.clip(years - p["year_built"].to_numpy(), 0, 80).astype(float),
        "zoning_far": far,
        "built_far": bsf / lot,
        "log_buildable_ratio": np.log(np.maximum(buildable / bsf, 1e-3)),
        "log_buildable_sf": np.log(buildable),
        "dist_station_km": p["dist_station_m"].to_numpy(float) / 1000.0,
        "x_km": p["x"].to_numpy(float) / 1000.0,
        "y_km": p["y"].to_numpy(float) / 1000.0,
        "log_assessed_psf_adj": np.log(roll["assessed_value"].to_numpy(float) / bsf) - roll_idx,
        "assess_age_months": np.array([(d.year - v.year) * 12 + d.month - v.month if pd.notna(v) else 24
                                       for v, d in zip(roll["valuation_date"], dates)], dtype=float),
    })
    return X[FEATURE_SETS[feature_set]]
