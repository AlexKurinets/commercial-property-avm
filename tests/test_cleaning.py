from datetime import date

import pandas as pd

from avm import cleaning


def deeds(**over):
    base = dict(record_id="D1", parcel_id="P1", sale_date=date(2024, 3, 1), price=2_500_000, deed_type="warranty",
                buyer="Northgate Capital LLC", seller="Ridgeline Partners LP", remarks="")
    rows = over.pop("rows", None) or [dict(base, **over)]
    return pd.DataFrame(rows)


def test_market_sale_passes():
    r = cleaning.classify(deeds())
    assert r["arms_length"].tolist() == [True]


def test_nominal_price_excluded():
    assert cleaning.classify(deeds(price=10))["exclusion_reason"].iloc[0] == "nominal price"


def test_partial_interest_excluded():
    r = cleaning.classify(deeds(remarks="undivided 50% interest"))
    assert r["exclusion_reason"].iloc[0] == "partial interest"


def test_quitclaim_excluded():
    assert cleaning.classify(deeds(deed_type="Quitclaim"))["exclusion_reason"].iloc[0] == "quitclaim deed"


def test_related_parties_by_distinctive_name_only():
    rel = cleaning.classify(deeds(buyer="Marlow Family Trust", seller="Marlow Properties LLC"))
    assert rel["exclusion_reason"].iloc[0] == "related parties"
    generic = cleaning.classify(deeds(buyer="Calder Capital LLC", seller="Dunmore Capital LLC"))
    assert generic["arms_length"].iloc[0]


def test_portfolio_within_batch_and_across_batches():
    a = dict(record_id="D1", parcel_id="P1", sale_date=date(2024, 3, 1), price=2_000_000, deed_type="warranty",
             buyer="Upton Ventures LP", seller="Ashby Holdings LLC", remarks="")
    b = dict(a, record_id="D2", parcel_id="P2")
    r = cleaning.classify(deeds(rows=[a, b]))
    assert set(r["exclusion_reason"]) == {"portfolio sale"}
    late = cleaning.classify(deeds(rows=[a]), earlier_buyer_dates={("Upton Ventures LP", date(2024, 3, 1))})
    assert late["exclusion_reason"].iloc[0] == "portfolio sale"


def test_price_far_from_assessment():
    r = cleaning.classify(deeds(price=500_000), assessed_known=pd.Series([3_000_000]))
    assert r["exclusion_reason"].iloc[0] == "price far from assessment"


def test_scaled_batch_is_quarantined_and_normal_batch_is_not():
    normal = deeds(rows=[dict(record_id=f"D{i}", parcel_id=f"P{i}", sale_date=date(2024, 3, 1),
                              price=1_000_000 + i * 1000, deed_type="warranty", buyer="A", seller="B", remarks="")
                         for i in range(40)])
    ok, _ = cleaning.check_batch(normal)
    assert ok
    scaled = normal.assign(price=normal["price"] / 1000)
    ok, why = cleaning.check_batch(scaled)
    assert not ok and "scaled" in why
