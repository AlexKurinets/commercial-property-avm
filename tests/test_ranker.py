import numpy as np
import pandas as pd

from avm import comps as C
from avm import ranker as R
from avm.simulate import BROKER_TRUTH


def simulated_lists(n_lists=400, size=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_lists):
        f = pd.DataFrame({"dist_km": rng.uniform(0, 6, size), "months_since": rng.uniform(0, 36, size),
                          "abs_log_size": np.abs(rng.normal(0, 0.5, size)), "age_diff": rng.uniform(0, 4, size),
                          "far_diff": rng.uniform(0, 3, size), "same_submarket": (rng.random(size) < 0.5).astype(float),
                          "used_diff": rng.uniform(0, 0.8, size)})
        f["list"] = k
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def top5_keep_rate(weights, lists, rng):
    kept = []
    for _, g in lists.groupby("list"):
        order = np.argsort(-C.score(weights, g[C.FEATURES]))[:5]
        p = C.score(BROKER_TRUTH, g.iloc[order][C.FEATURES])
        kept.append((rng.random(5) < p).mean())
    return float(np.mean(kept))


def test_ranker_fit_on_clicks_beats_the_hand_weights():
    rng = np.random.default_rng(1)
    train = simulated_lists(seed=2)
    train["kept"] = rng.random(len(train)) < C.score(BROKER_TRUTH, train[C.FEATURES])
    w = R.fit(train)
    for f in ["months_since", "same_submarket", "used_diff", "dist_km"]:
        assert np.sign(w[f]) == np.sign(BROKER_TRUTH[f]), f
    test = simulated_lists(n_lists=300, seed=3)
    assert top5_keep_rate(w, test, np.random.default_rng(4)) > top5_keep_rate(C.HAND_WEIGHTS, test, np.random.default_rng(4)) + 0.05


def test_seeded_rankers_refit_after_enough_labels(conn):
    rankers = conn.execute("SELECT n_labels FROM rankers ORDER BY ranker_id").fetchall()
    assert rankers[0]["n_labels"] == 0
    assert len(rankers) >= 2
    gaps = np.diff([r["n_labels"] for r in rankers[1:]])
    assert (gaps >= R.MIN_NEW_LABELS).all()


def test_feedback_labels_carry_the_features_they_were_shown_with(conn):
    labels = R.labels_from_db(conn)
    assert len(labels) > 0
    assert labels[C.FEATURES].notna().all().all()
    assert labels["exploration"].any()
