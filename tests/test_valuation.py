from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from avm import comps as C
from avm import features as F
from avm import index as I
from avm import ingest
from avm import valuation as V
from avm.synth import CLASSES, TEST_WORLD, month_start


def test_index_tracks_the_true_market(conn, world):
    idx = I.load(conn)
    truth = world.true_index
    for c in CLASSES:
        ci = idx.by_class[c]
        t = truth[truth["asset_class"] == c].set_index("month")["log_index"]
        est = pd.Series(ci.log_index, index=ci.months)
        common = [m for m in est.index if m in t.index and m >= date(2020, 7, 1)]
        diff = (est[common] - est[common].mean()) - (t[common] - t[common].mean())
        assert np.sqrt(np.mean(diff ** 2)) < 0.05, c


def test_index_ignores_a_cluster_of_non_market_sales():
    rng = np.random.default_rng(0)
    months = pd.date_range("2022-01-01", "2023-12-01", freq="MS").date
    rows = []
    for k, m in enumerate(months):
        for _ in range(25):
            bsf = float(rng.uniform(5_000, 50_000))
            rows.append(dict(sale_date=m, price=bsf * 200 * np.exp(0.01 * k + rng.normal(0, 0.1)), building_sf=bsf,
                             lot_sf=bsf * 2, zoning_far=1.0, year_built=1990, dist_station_m=3000,
                             submarket_id="a"))
    clean = pd.DataFrame(rows)
    dirty = pd.concat([clean, clean.iloc[:8].assign(price=lambda d: d["price"] * 0.3, sale_date=months[12])])
    a = I.fit_class(clean, "office", months[0], months[-1])
    b = I.fit_class(dirty, "office", months[0], months[-1])
    assert abs(a.at(months[12]) - b.at(months[12])) < 0.03
    assert abs(a.at(months[-1]) - 0.01 * 23) < 0.05


def test_features_never_use_a_roll_published_after_the_sale(conn, snap):
    sales = ingest.sales_frame(conn, date(2024, 12, 31))
    roll = snap.assessment_known_at(sales["parcel_id"], sales["sale_date"])
    assert (pd.to_datetime(roll["published_on"]).dt.date.to_numpy() <= sales["sale_date"].to_numpy()).all()
    leaky = snap.assessment_known_at(sales["parcel_id"], sales["sale_date"], leaky=True)
    before_last = sales["sale_date"] < date(2024, 1, 1)
    assert (pd.to_datetime(leaky["published_on"]).dt.date.to_numpy()[before_last]
            > sales["sale_date"].to_numpy()[before_last]).all()


def test_lookahead_guard_raises(conn, snap):
    idx = I.load(conn)
    snap.assessments = snap.assessments.assign(published_on=date(2030, 1, 1))
    snap.__post_init__()
    with pytest.raises(AssertionError):
        F.build(snap, ["P100000"], [date(2024, 6, 1)], idx)


def test_features_carry_no_calendar_time(conn, snap):
    # within one roll year, the same property gets the same features on any date: the model
    # sees the market level only through the index, never through the calendar
    idx = I.load(conn)
    pids = list(snap.parcels.index[:50])
    a = F.build(snap, pids, [date(2024, 2, 1)] * 50, idx)
    b = F.build(snap, pids, [date(2024, 2, 1)] * 50, idx)
    later = F.build(snap, pids, [date(2024, 11, 1)] * 50, idx)
    assert a.equals(b)
    pd.testing.assert_frame_equal(a.drop(columns=["assess_age_months"]), later.drop(columns=["assess_age_months"]))
    assert not set(F.LAND_TERMS) & set(F.FEATURE_SETS["building_only"])


def _subject(snap, n=40):
    p = snap.parcels
    return p[p["asset_class"] == "industrial"].iloc[:n]


def test_candidates_respect_class_window_size_and_knowledge(conn, snap):
    as_of, known = date(2024, 9, 15), date(2024, 8, 31)
    checked = 0
    for _, s in _subject(snap).iterrows():
        c, radius = C.candidates(conn, s["parcel_id"], as_of, known)
        if c.empty:
            continue
        checked += 1
        assert (c["asset_class"] == s["asset_class"]).all()
        assert (c["parcel_id"] != s["parcel_id"]).all()
        assert (c["sale_date"] < as_of).all() and (c["sale_date"] >= as_of - timedelta(days=3 * 366)).all()
        assert c["building_sf"].between(s["building_sf"] / 3, s["building_sf"] * 3).all()
        assert (c["dist_m"] <= radius).all()
        known_ok = conn.execute("SELECT bool_and(available_on <= %s) AS ok FROM sales WHERE sale_id = ANY(%s)",
                                (known, [int(x) for x in c["sale_id"]])).fetchone()["ok"]
        assert known_ok
        if radius > C.RADII_M[0]:
            smaller = C.RADII_M[C.RADII_M.index(radius) - 1]
            assert (c["dist_m"] <= smaller).sum() < C.MIN_CANDIDATES
    assert checked > 20


def test_time_adjustment_moves_old_comps_to_the_valuation_date(conn, snap):
    idx = I.load(conn)
    s = _subject(snap, 5).iloc[0]
    as_of = date(2024, 12, 15)
    c, _ = C.candidates(conn, s["parcel_id"], as_of, as_of)
    idx.by_class["industrial"].coefficients = dict(idx.coef("industrial"), age=0.0)  # isolate the time term
    adj = C.adjusted_log_psf(s, c, idx, as_of)
    same = c.assign(sale_date=as_of)
    adj_same = C.adjusted_log_psf(s, same, idx, as_of)
    expected = idx.by_class["industrial"].at(as_of) - np.array([idx.by_class["industrial"].at(d) for d in c["sale_date"]])
    assert np.allclose(adj - adj_same, expected)


def test_weighted_median():
    assert C.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert C.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 5.0])) == 3.0


def test_display_list_adds_two_lower_ranked_checks(conn, engine):
    p = engine.snap.parcels
    pid = p[p["asset_class"] == "multifamily"].index[3]
    v = engine.value(conn, pid, date(2024, 12, 31), date(2024, 12, 31), np.random.default_rng(1))
    t = v.comps.table
    main, exp = t[~t["exploration"]], t[t["exploration"]]
    assert len(main) <= C.SHOW and list(main["rank"]) == sorted(main["rank"])
    if len(v.comps.candidates) > C.SHOW + 1:
        assert len(exp) == C.EXPLORE and (exp["rank"] > C.SHOW).all()


@pytest.mark.parametrize("n_good,low,high,ok", [(5, 0.85, 1.15, True), (2, 0.85, 1.15, False), (5, 0.70, 1.20, False)])
def test_publish_rule(n_good, low, high, ok):
    assert V.publish_decision(n_good, 1.0, low, high)[0] is ok


def test_calibration_recovers_quantiles_and_prefers_the_better_estimate():
    rng = np.random.default_rng(3)
    n = 4000
    spread = rng.uniform(0.02, 0.25, n)
    d = V.difficulty(spread)
    actual = np.exp(rng.normal(14, 1, n))
    value = actual * np.exp(-rng.normal(0, 1, n) * d)
    model = actual * np.exp(rng.normal(0, 0.10, n))
    comp = actual * np.exp(rng.normal(0, 0.20, n))
    s = pd.DataFrame(dict(month=date(2024, 6, 1), asset_class="retail", actual=actual, value=value, model_value=model,
                          comp_value=comp, n_good_comps=5, spread=spread))
    cal = V.calibrate(s, date(2024, 7, 1))["retail"]
    assert abs(cal.q_low + 1.28) < 0.1 and abs(cal.q_high - 1.28) < 0.1
    assert cal.w_model > 0.7


def test_live_ranges_cover_about_80_percent(conn):
    s = pd.DataFrame(conn.execute("SELECT actual, low, high FROM monthly_scores WHERE role = 'champion'").fetchall())
    cov = ((s["actual"] >= s["low"]) & (s["actual"] <= s["high"])).mean()
    assert 0.65 <= cov <= 0.92, cov


def test_every_valuation_is_traceable(conn):
    r = conn.execute("SELECT count(*) FILTER (WHERE model_id IS NULL OR ranker_id IS NULL OR index_fit_id IS NULL) AS bad, "
                     "count(*) AS n FROM valuations").fetchone()
    assert r["n"] > 0 and r["bad"] == 0
    orphan = conn.execute("SELECT count(*) AS n FROM valuations v WHERE n_good_comps > 0 AND NOT EXISTS "
                          "(SELECT 1 FROM valuation_comps c WHERE c.valuation_id = v.valuation_id)").fetchone()["n"]
    assert orphan == 0


def test_live_scores_are_out_of_sample(conn):
    bad = conn.execute(
        "SELECT count(*) AS n FROM monthly_scores ms JOIN models m USING (model_id) JOIN sales s USING (sale_id) "
        "WHERE ms.role IN ('champion', 'challenger', 'frozen', 'backtest') AND s.available_on <= m.trained_through"
    ).fetchone()["n"]
    assert bad == 0


def test_one_retrain_run_per_live_month_and_one_champion(conn):
    runs = pd.DataFrame(conn.execute("SELECT * FROM retrain_runs ORDER BY month").fetchall())
    live_months = (TEST_WORLD.end.year - TEST_WORLD.launch.year) * 12 + TEST_WORLD.end.month - TEST_WORLD.launch.month + 1
    assert len(runs) == live_months
    assert runs["decision"].iloc[0] == "none"
    assert set(runs["decision"].iloc[1:]) <= {"promoted", "held back"}
    champs = conn.execute("SELECT count(*) AS n FROM models WHERE status = 'champion'").fetchone()["n"]
    assert champs == 1


def test_bad_batch_held_and_resent(conn):
    bid = f"county-b-{TEST_WORLD.bad_batch_month:%Y-%m}"
    b = {r["batch_id"]: r for r in conn.execute("SELECT * FROM ingest_batches WHERE batch_id LIKE %s", (bid + "%",))}
    assert b[bid]["status"] == "quarantined"
    assert b[bid + "-resent"]["status"] == "loaded"
    n = conn.execute("SELECT count(*) AS n FROM deed_records WHERE batch_id = %s", (bid,)).fetchone()["n"]
    assert n == 0


def test_ablations_reproduce_both_production_mistakes(seeded):
    ab = seeded["ablations"].set_index("variant")
    assert ab.loc["building_only", "mdape_unused_density"] > ab.loc["full", "mdape_unused_density"]
    assert ab.loc["building_only", "bias_unused_density"] < ab.loc["full", "bias_unused_density"]
    assert ab.loc["leaky_roll", "mdape"] < ab.loc["full", "mdape"]
