"""Monthly price index per asset class.

A hedonic time-dummy regression: log price per sq ft on property characteristics plus one term
per month. A penalty on each month's distance from the line through its neighbours keeps a
thin month from swinging the index while still letting a steady rise or fall through, and a
few rounds of Huber reweighting keep stray non-market sales from pulling it. The same regression's characteristic coefficients drive the comparable
adjustments.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .synth import CLASSES, month_start, months_between

SMOOTHING = 1500.0
FIRST_DIFF = 2.0
HUBER_C = 1.345
HEDONIC = ["log_bsf_c", "age", "log_buildable_ratio", "station"]


def hedonic_columns(df: pd.DataFrame, sale_dates) -> pd.DataFrame:
    """Characteristics used by the index regression and by comp adjustments."""
    years = np.array([d.year for d in sale_dates])
    return pd.DataFrame({
        "log_bsf_c": np.log(df["building_sf"].to_numpy(float)) - 10.0,
        "age": np.clip(years - df["year_built"].to_numpy(), 0, 60) / 10.0,
        "log_buildable_ratio": np.log(np.maximum(df["zoning_far"].to_numpy(float) * df["lot_sf"].to_numpy(float)
                                                 / df["building_sf"].to_numpy(float), 1.0)),
        "station": np.exp(-df["dist_station_m"].to_numpy(float) / 600.0),
    }, index=df.index)


@dataclass
class ClassIndex:
    asset_class: str
    fitted_on: date
    months: list[date]
    log_index: np.ndarray
    coefficients: dict
    n_sales: int

    def __post_init__(self):
        self._pos = {m: k for k, m in enumerate(self.months)}

    def at(self, when: date) -> float:
        m = month_start(when)
        if m <= self.months[0]:
            return float(self.log_index[0])
        if m >= self.months[-1]:
            return float(self.log_index[-1])
        return float(self.log_index[self._pos[m]])


class IndexSet:
    def __init__(self, by_class: dict[str, ClassIndex], fit_ids: dict[str, int] | None = None):
        self.by_class = by_class
        self.fit_ids = fit_ids or {}

    def at(self, classes, dates) -> np.ndarray:
        return np.array([self.by_class[c].at(d) for c, d in zip(classes, dates)])

    def coef(self, asset_class: str) -> dict:
        return self.by_class[asset_class].coefficients

    @property
    def fitted_on(self) -> date:
        return max(ci.fitted_on for ci in self.by_class.values())


def fit_class(sales: pd.DataFrame, asset_class: str, start: date, fitted_on: date,
              smoothing: float = SMOOTHING) -> ClassIndex:
    """sales: arm's-length sales of one class with parcel characteristics, price and sale_date."""
    months = months_between(start, fitted_on)
    pos = {m: k for k, m in enumerate(months)}
    s = sales[sales["sale_date"] <= fitted_on]
    y = np.log(s["price"].to_numpy(float) / s["building_sf"].to_numpy(float))
    H = hedonic_columns(s, list(s["sale_date"]))
    subs = sorted(s["submarket_id"].unique())
    S = np.column_stack([(s["submarket_id"] == sm).to_numpy(float) for sm in subs[1:]]) if len(subs) > 1 \
        else np.zeros((len(s), 0))
    M = len(months)
    T = np.zeros((len(s), M - 1))
    mi = np.array([pos[month_start(d)] for d in s["sale_date"]])
    for r, k in enumerate(mi):
        if k > 0:
            T[r, k - 1] = 1.0
    X = np.column_stack([np.ones(len(s)), H.to_numpy(), S, T])
    nb = 1 + H.shape[1] + S.shape[1]
    # penalties on the month terms (month 0 is fixed at zero): a strong one on the second
    # difference keeps each month near the line through its neighbours without flattening a
    # steady trend, and a weak one on the first difference steadies the latest months
    full_cols = lambda k: nb + k - 1  # column of month k (k >= 1)
    D2 = np.zeros((M - 2, X.shape[1]))
    for k in range(1, M - 1):
        for j, c in ((k - 1, 1.0), (k, -2.0), (k + 1, 1.0)):
            if j >= 1:
                D2[k - 1, full_cols(j)] = c
    D1 = np.zeros((M - 1, X.shape[1]))
    for k in range(1, M):
        D1[k - 1, full_cols(k)] = 1.0
        if k > 1:
            D1[k - 1, full_cols(k - 1)] = -1.0
    D = np.vstack([np.sqrt(smoothing) * D2, np.sqrt(FIRST_DIFF) * D1])
    R = np.zeros((nb, X.shape[1]))
    R[np.arange(nb), np.arange(nb)] = 1e-3
    w = np.ones(len(s))
    for _ in range(4):
        sw = np.sqrt(w)
        A = np.vstack([X * sw[:, None], D, R])
        b = np.concatenate([y * sw, np.zeros(D.shape[0] + nb)])
        beta = np.linalg.lstsq(A, b, rcond=None)[0]
        resid = y - X @ beta
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9
        u = np.abs(resid) / (HUBER_C * scale)
        w = np.where(u <= 1, 1.0, 1.0 / u)
    theta = np.concatenate([[0.0], beta[nb:]])
    coef = {"intercept": float(beta[0])}
    coef.update({h: float(v) for h, v in zip(HEDONIC, beta[1:1 + H.shape[1]])})
    coef["submarkets"] = {subs[0]: 0.0, **{sm: float(v) for sm, v in zip(subs[1:], beta[1 + H.shape[1]:nb])}}
    coef["resid_scale"] = float(scale)
    return ClassIndex(asset_class, fitted_on, months, theta, coef, int(len(s)))


def fit_all(sales: pd.DataFrame, start: date, fitted_on: date) -> IndexSet:
    return IndexSet({c: fit_class(sales[sales["asset_class"] == c], c, start, fitted_on) for c in CLASSES})


def save(conn, idx: IndexSet) -> dict[str, int]:
    ids = {}
    for c, ci in idx.by_class.items():
        row = conn.execute(
            "INSERT INTO index_fits (asset_class, fitted_on, n_sales, coefficients) VALUES (%s,%s,%s,%s) "
            "ON CONFLICT (asset_class, fitted_on) DO UPDATE SET n_sales = EXCLUDED.n_sales, "
            "coefficients = EXCLUDED.coefficients RETURNING fit_id",
            (c, ci.fitted_on, ci.n_sales, json.dumps(ci.coefficients))).fetchone()
        fid = row["fit_id"]
        conn.execute("DELETE FROM index_values WHERE fit_id = %s", (fid,))
        with conn.cursor() as cur:
            with cur.copy("COPY index_values (fit_id, month, log_index) FROM STDIN") as cp:
                for m, v in zip(ci.months, ci.log_index):
                    cp.write_row((fid, m, float(v)))
        ids[c] = fid
    idx.fit_ids = ids
    return ids


def load(conn, fitted_on: date | None = None) -> IndexSet:
    """Latest fit per class on or before fitted_on (latest overall if None)."""
    by_class, ids = {}, {}
    for c in CLASSES:
        q = "SELECT * FROM index_fits WHERE asset_class = %s"
        args = [c]
        if fitted_on is not None:
            q += " AND fitted_on <= %s"
            args.append(fitted_on)
        f = conn.execute(q + " ORDER BY fitted_on DESC LIMIT 1", args).fetchone()
        if f is None:
            raise LookupError(f"no index fit for {c}")
        vals = conn.execute("SELECT month, log_index FROM index_values WHERE fit_id = %s ORDER BY month",
                            (f["fit_id"],)).fetchall()
        by_class[c] = ClassIndex(c, f["fitted_on"], [v["month"] for v in vals],
                                 np.array([v["log_index"] for v in vals]), f["coefficients"], f["n_sales"])
        ids[c] = f["fit_id"]
    return IndexSet(by_class, ids)
