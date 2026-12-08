"""Walk-forward backtest of the model alone, used for the two ablations in the README.

Each quarter of the window is predicted by a model trained only on sales known before that
quarter began. Variants:

  full           the production feature set, assessment as known on the sale date
  building_only  drops lot size and allowed density, so land value is invisible
  leaky_roll     joins the roll published after each sale, which the assessor set after
                 seeing that sale

"High unused density" means zoning allows at least five times the floor area that stands on
the lot today, the properties that tend to sell on land value.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import features as F
from . import index as I
from . import ingest
from . import model as M
from .synth import month_start

VARIANTS = {"full": ("full", False), "building_only": ("building_only", False), "leaky_roll": ("full", True)}
UNUSED_DENSITY_RATIO = 5.0


def quarters(start: date, end: date) -> list[tuple[date, date]]:
    out, q = [], month_start(start)
    while q <= end:
        nxt = date(q.year + (q.month > 9), (q.month + 2) % 12 + 1, 1)
        out.append((q, min(nxt - timedelta(days=1), end)))
        q = nxt
    return out


def run(conn, snap: F.Snapshot, start: date, end: date, index_start: date, variants=VARIANTS) -> pd.DataFrame:
    rows = []
    for name, (fset, leaky) in variants.items():
        preds = []
        for q0, q1 in quarters(start, end):
            known = q0 - timedelta(days=1)
            train = ingest.sales_frame(conn, known)
            idx = I.fit_all(train, index_start, known)
            mdl = M.train(snap, train, idx, known, feature_set=fset, leaky=leaky)
            test = ingest.sales_frame(conn, q1, since=q0)
            if test.empty:
                continue
            pv = M.value(mdl, snap, test["parcel_id"], test["sale_date"], idx, leaky=leaky)
            preds.append(test.assign(pred=pv))
        p = pd.concat(preds, ignore_index=True)
        err = p["pred"] / p["price"] - 1.0
        ratio = p["zoning_far"] * p["lot_sf"] / p["building_sf"]
        hi = ratio >= UNUSED_DENSITY_RATIO
        rows.append(dict(variant=name, n_sales=len(p), mdape=float(np.median(np.abs(err))),
                         n_unused_density=int(hi.sum()), mdape_unused_density=float(np.median(np.abs(err[hi]))),
                         bias_unused_density=float(np.median(err[hi])), window_start=start, window_end=end))
    return pd.DataFrame(rows)


def save(conn, df: pd.DataFrame) -> None:
    conn.execute("DELETE FROM ablations")
    for r in df.itertuples():
        conn.execute("INSERT INTO ablations (variant, n_sales, mdape, n_unused_density, mdape_unused_density, "
                     "bias_unused_density, window_start, window_end) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                     (r.variant, r.n_sales, r.mdape, r.n_unused_density, r.mdape_unused_density,
                      r.bias_unused_density, r.window_start, r.window_end))
