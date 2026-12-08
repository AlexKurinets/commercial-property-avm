"""The comparable ranker: logistic regression on brokers' keep and drop clicks.

Brokers only click on what they're shown, so a ranker trained on the top eight alone learns
which of those to drop and never learns which lower-ranked sale it buried. Every list
therefore carries two lower-ranked candidates, marked as such, and their clicks are labels
like any other.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
from sklearn.linear_model import LogisticRegression

from .comps import FEATURES, HAND_WEIGHTS

MIN_NEW_LABELS = 200


def fit(labels: pd.DataFrame) -> dict:
    X = labels[FEATURES].to_numpy(float)
    y = labels["kept"].astype(int).to_numpy()
    lr = LogisticRegression(C=1.0, max_iter=2000)
    lr.fit(X, y)
    w = {"intercept": float(lr.intercept_[0])}
    w.update({f: float(c) for f, c in zip(FEATURES, lr.coef_[0])})
    return w


def save(conn, weights: dict, fitted_on: date, n_labels: int, note: str = "") -> int:
    return conn.execute("INSERT INTO rankers (fitted_on, n_labels, weights, note) VALUES (%s,%s,%s,%s) "
                        "RETURNING ranker_id", (fitted_on, n_labels, json.dumps(weights), note)).fetchone()["ranker_id"]


def load_latest(conn) -> tuple[int, dict]:
    r = conn.execute("SELECT ranker_id, weights FROM rankers ORDER BY fitted_on DESC, ranker_id DESC LIMIT 1").fetchone()
    if r is None:
        raise LookupError("no ranker")
    return r["ranker_id"], r["weights"]


def ensure_hand_ranker(conn, on: date) -> int:
    r = conn.execute("SELECT ranker_id FROM rankers ORDER BY ranker_id LIMIT 1").fetchone()
    if r:
        return r["ranker_id"]
    return save(conn, HAND_WEIGHTS, on, 0, "hand-set starting weights")


def labels_from_db(conn) -> pd.DataFrame:
    """All feedback joined to the ranker features stored with each shown comparable."""
    rows = conn.execute(
        "SELECT f.valuation_id, f.sale_id, f.kept, f.created_on, vc.rank, vc.exploration, vc.score, vc.features "
        "FROM comp_feedback f JOIN valuation_comps vc USING (valuation_id, sale_id) "
        "ORDER BY f.created_on, f.valuation_id, vc.rank").fetchall()
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["valuation_id", "sale_id", "kept", "created_on", "rank", "exploration", "score"]
                            + FEATURES)
    feats = pd.DataFrame(list(df.pop("features")))
    return pd.concat([df, feats[FEATURES]], axis=1)


def keep_rate_top5(labels: pd.DataFrame) -> float:
    top = labels[(~labels["exploration"]) & (labels["rank"] <= 5)]
    return float(top["kept"].mean()) if len(top) else float("nan")

