"""LightGBM on index-adjusted log price per sq ft.

Trees can't extrapolate a trend, so the model never sees calendar time. It learns what a
property is worth relative to its asset class's market level on the sale date, and the price
index (refit every month) carries that to the valuation date.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features as F
from .config import settings
from .index import IndexSet

PARAMS = dict(objective="regression", learning_rate=0.04, num_leaves=31, min_child_samples=25,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=7,
              deterministic=True, force_row_wise=True, verbose=-1)
ROUNDS = 450
HALF_LIFE_YEARS = 4.0


@dataclass
class TrainedModel:
    booster: lgb.Booster
    feature_set: str
    trained_through: date
    n_train: int
    model_id: int | None = None
    name: str = ""

    def predict_log_adj(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[F.FEATURE_SETS[self.feature_set]], num_threads=settings().lgbm_threads)


def target(sales: pd.DataFrame, index: IndexSet) -> np.ndarray:
    li = index.at(sales["asset_class"], sales["sale_date"])
    return np.log(sales["price"].to_numpy(float) / sales["building_sf"].to_numpy(float)) - li


def train(snap: F.Snapshot, sales: pd.DataFrame, index: IndexSet, trained_through: date,
          feature_set: str = "full", leaky: bool = False) -> TrainedModel:
    X = F.build(snap, sales["parcel_id"], sales["sale_date"], index, feature_set, leaky=leaky)
    y = target(sales, index)
    age_years = np.array([(trained_through - d).days / 365.25 for d in sales["sale_date"]])
    w = 0.5 ** (age_years / HALF_LIFE_YEARS)
    params = dict(PARAMS, num_threads=settings().lgbm_threads)
    ds = lgb.Dataset(X, y, weight=w, categorical_feature=[c for c in F.CATEGORICAL if c in X.columns],
                     free_raw_data=True)
    booster = lgb.train(params, ds, num_boost_round=ROUNDS)
    return TrainedModel(booster, feature_set, trained_through, len(sales))


def value(model: TrainedModel, snap: F.Snapshot, parcel_ids, dates, index: IndexSet,
          leaky: bool = False) -> np.ndarray:
    parcel_ids, dates = list(parcel_ids), list(dates)
    X = F.build(snap, parcel_ids, dates, index, model.feature_set, leaky=leaky)
    p = snap.parcels.loc[parcel_ids]
    li = index.at(p["asset_class"], dates)
    return np.exp(model.predict_log_adj(X) + li) * p["building_sf"].to_numpy(float)


def save(conn, model: TrainedModel, name: str, status: str, promoted_on: date | None = None) -> int:
    row = conn.execute(
        "INSERT INTO models (name, trained_through, feature_set, n_train, params, artifact, status, promoted_on) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING model_id",
        (name, model.trained_through, model.feature_set, model.n_train,
         json.dumps(dict(PARAMS, rounds=ROUNDS, half_life_years=HALF_LIFE_YEARS)),
         model.booster.model_to_string(), status, promoted_on)).fetchone()
    model.model_id, model.name = row["model_id"], name
    return row["model_id"]


def load(conn, model_id: int | None = None) -> TrainedModel:
    q = "SELECT * FROM models WHERE " + ("model_id = %s" if model_id else "status = 'champion'") + \
        " ORDER BY promoted_on DESC NULLS LAST, model_id DESC LIMIT 1"
    r = conn.execute(q, (model_id,) if model_id else ()).fetchone()
    if r is None:
        raise LookupError("no model")
    m = TrainedModel(lgb.Booster(model_str=r["artifact"]), r["feature_set"], r["trained_through"], r["n_train"])
    m.model_id, m.name = r["model_id"], r["name"]
    return m
