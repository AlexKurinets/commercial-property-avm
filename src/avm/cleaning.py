"""Arm's-length rules for deed records, and the batch check that runs before them.

A recorded transfer is only a market price if a willing buyer and seller dealt at arm's length
for the whole property. About a fifth of commercial deed records fail that, and each rule
below names the reason it excluded a record so the exclusions can be audited.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NOMINAL_PRICE = 20_000
GENERIC_TOKENS = {"the", "family", "trust", "holdings", "llc", "lp", "properties", "capital", "partners", "realty",
                  "investments", "ventures", "inc", "co"}
INTEREST_RE = re.compile(r"\binterest\b", re.IGNORECASE)
RATIO_LOW, RATIO_HIGH = 0.35, 3.0

# A normal county batch has a few percent nominal-price deeds. A batch far above that has
# usually been delivered in the wrong units, so the whole batch is held back instead of
# dropping its rows one by one as "nominal".
MAX_NOMINAL_SHARE = 0.25


def distinctive_tokens(name: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", name.lower()) if t not in GENERIC_TOKENS and len(t) > 2}


def check_batch(batch: pd.DataFrame) -> tuple[bool, str]:
    """Return (ok, reason). Runs on a whole feed batch before any row is classified."""
    if batch.empty:
        return True, ""
    share = float((batch["price"] < NOMINAL_PRICE).mean())
    if share > MAX_NOMINAL_SHARE:
        return False, (f"{share:.0%} of {len(batch)} records priced under ${NOMINAL_PRICE:,}, against a few percent "
                       f"normally; prices look scaled, batch held for the feed to re-send")
    return True, ""


def classify(records: pd.DataFrame, assessed_known: pd.Series | None = None,
             earlier_buyer_dates: set[tuple[str, object]] | None = None) -> pd.DataFrame:
    """Add arms_length and exclusion_reason to deed records.

    assessed_known: assessed value from the roll published before each sale date, aligned to records.
    earlier_buyer_dates: (buyer, sale_date) pairs already loaded, so a portfolio split across
    batches is still caught.
    """
    r = records.copy()
    reason = np.full(len(r), "", dtype=object)

    def mark(mask, why):
        mask = np.asarray(mask, dtype=bool) & (reason == "")
        reason[mask] = why

    mark(r["price"] < NOMINAL_PRICE, "nominal price")
    mark(r["remarks"].fillna("").str.contains(INTEREST_RE), "partial interest")
    mark(r["deed_type"].str.lower() == "quitclaim", "quitclaim deed")
    related = [bool(distinctive_tokens(b) & distinctive_tokens(s)) for b, s in zip(r["buyer"], r["seller"])]
    mark(related, "related parties")
    key = list(zip(r["buyer"], r["sale_date"]))
    counts = pd.Series(key).value_counts()
    earlier = earlier_buyer_dates or set()
    portfolio = [counts[k] > 1 or k in earlier for k in key]
    mark(portfolio, "portfolio sale")
    if assessed_known is not None:
        ratio = r["price"].to_numpy(dtype=float) / assessed_known.to_numpy(dtype=float)
        mark((ratio < RATIO_LOW) | (ratio > RATIO_HIGH), "price far from assessment")
    r["exclusion_reason"] = reason
    r["arms_length"] = reason == ""
    return r
