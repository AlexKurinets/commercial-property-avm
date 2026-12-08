"""Seed the system by replaying the synthetic market month by month.

Before launch: load parcels and rolls, ingest every deed batch, fit the index, run a
walk-forward backtest over the last twelve months to calibrate the blend and the range, and
train the launch model.

Each month after launch, in the order the real system runs:
  1. website requests come in and become Pipedrive deals; brokers value properties in the
     workbench and click keep or drop on the comparables; won deals post back by webhook and a
     broker confirms the price;
  2. the month's county batches are checked and ingested;
  3. the month's new sales are scored by the live model, by last month's challenger (in
     shadow) and by the frozen launch model, before anything trains on them;
  4. the challenger goes live unless its median error on those sales is more than a point worse
     than the live model's;
  5. the index, the blend and range calibration and (with 200 new labels) the ranker are refit,
     and a new challenger is trained for next month's shadow run.

The brokers' keep/drop behaviour comes from a hidden preference model below. The valuation
code never sees it; the ranker has to learn it from clicks.
"""
from __future__ import annotations

import uuid
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import comps as C
from . import crm, db, ingest
from . import index as I
from . import model as M
from . import ranker as R
from . import valuation as V
from .features import Snapshot
from .synth import World, WorldConfig, bad_batch, build_world, contact, month_start, months_between

# How brokers actually choose comparables: same submarket, recency and similar redevelopment
# potential matter far more, and distance far less, than the hand-set starting weights assume.
BROKER_TRUTH = {"intercept": 1.5, "dist_km": -0.1, "months_since": -0.08, "abs_log_size": -1.5, "age_diff": -0.2,
                "far_diff": -0.3, "same_submarket": 3.5, "used_diff": -9.0}
WIN_SHARE = 0.4
# A one-month shadow run on about 55 sales can't separate two models a point apart, so the
# challenger goes live unless it is worse by more than that.
PROMOTE_TOLERANCE = 0.01
BROKERS = ["broker-ak", "broker-jl", "broker-mr", "broker-ts", "broker-vp"]


def mdape(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.median(np.abs(p / a - 1.0))) if len(a) else float("nan")


class Sim:
    def __init__(self, conn, cfg: WorldConfig, client=None, deliver_webhooks_inline: bool = True, log=print):
        self.conn, self.cfg, self.client, self.log = conn, cfg, client, log
        self.inline = deliver_webhooks_inline
        self.rng = np.random.default_rng(cfg.seed + 101)
        self.world: World | None = None
        self.pending_wins: list[tuple[date, int, float]] = []
        self.win_parcels: set[str] = set()
        self.request_ids = uuid.UUID(int=cfg.seed)

    # ------------------------------------------------------------------------------------
    def deliver(self, m: date, snap: Snapshot) -> list[dict]:
        w, out = self.world, []
        bad_id, bad = bad_batch(w.deeds, self.cfg)
        for feed in ["county-a", "county-b"]:
            bid = f"{feed}-{m:%Y-%m}"
            b = w.deeds[w.deeds["batch_id"] == bid]
            if bid == bad_id:
                b = bad
            out.append(ingest.ingest_batch(self.conn, snap, b, bid, feed, m))
        prev = month_start(m - timedelta(days=1))
        if prev == month_start(self.cfg.bad_batch_month):
            b = w.deeds[w.deeds["batch_id"] == bad_id]
            out.append(ingest.ingest_batch(self.conn, snap, b, bad_id + "-resent", "county-b", m,
                                           available_on=date(m.year, m.month, 10)))
        return out

    def score(self, engine: V.Engine, sales: pd.DataFrame, known_by: date, role: str, month: date) -> pd.DataFrame:
        if sales.empty:
            return pd.DataFrame()
        vals = engine.value_many(self.conn, sales["parcel_id"], sales["sale_date"], known_by, rng=None)
        rows = pd.DataFrame(dict(
            month=month, role=role, model_id=engine.model.model_id, sale_id=sales["sale_id"].to_numpy(),
            asset_class=sales["asset_class"].to_numpy(), actual=sales["price"].to_numpy(float),
            model_value=[v.model_value for v in vals], comp_value=[v.comp_value for v in vals],
            value=[v.value for v in vals], low=[v.low for v in vals], high=[v.high for v in vals],
            n_good_comps=[v.n_good for v in vals], spread=[v.spread for v in vals]))
        db.copy_rows(self.conn, "monthly_scores", list(rows.columns),
                     ((r.month, r.role, int(r.model_id), int(r.sale_id), r.asset_class, float(r.actual),
                       float(r.model_value), None if r.comp_value is None or pd.isna(r.comp_value) else float(r.comp_value),
                       float(r.value), float(r.low), float(r.high), int(r.n_good_comps), float(r.spread))
                      for r in rows.itertuples()))
        return rows

    def all_scores(self, roles=("backtest", "champion")) -> pd.DataFrame:
        return pd.DataFrame(self.conn.execute(
            "SELECT month, role, asset_class, actual, model_value, comp_value, value, n_good_comps, spread "
            "FROM monthly_scores WHERE role = ANY(%s)", (list(roles),)).fetchall())

    # ------------------------------------------------------------------------------------
    def workbench_month(self, engine: V.Engine, m: date, known_by: date) -> int:
        p = self.world.parcels
        picks = self.rng.choice(len(p), self.cfg.workbench_per_month, replace=False)
        n_labels = 0
        for k in picks:
            pid = p.iloc[k]["parcel_id"]
            day = date(m.year, m.month, int(self.rng.integers(1, 28)))
            v = engine.value(self.conn, pid, day, known_by, rng=self.rng)
            if v.comps.table.empty:
                continue
            vid = engine.record(self.conn, v, "workbench")
            t = v.comps.table
            prob = C.score(BROKER_TRUTH, t[C.FEATURES])
            kept = self.rng.random(len(t)) < prob
            broker = BROKERS[int(self.rng.integers(len(BROKERS)))]
            db.copy_rows(self.conn, "comp_feedback", ["valuation_id", "sale_id", "kept", "broker", "created_on"],
                         ((vid, int(s), bool(kk), broker, day) for s, kk in zip(t["sale_id"], kept)))
            n_labels += len(t)
        return n_labels

    def web_month(self, engine: V.Engine, m: date, known_by: date) -> None:
        w = self.world
        al = w.deeds[w.deeds["kind"] == "arms_length"]
        nxt = date(m.year + (m.month == 12), m.month % 12 + 1, 1)
        horizon = nxt + timedelta(days=180)
        upcoming = al[(al["sale_date"] >= nxt) & (al["sale_date"] < horizon)].drop_duplicates("parcel_id")
        n = int(self.rng.poisson(self.cfg.web_per_month))
        for _ in range(n):
            day = date(m.year, m.month, int(self.rng.integers(1, 28)))
            future = None
            if self.rng.random() < 0.3 and len(upcoming):
                future = upcoming.iloc[int(self.rng.integers(len(upcoming)))]
                pid = future["parcel_id"]
            else:
                pid = w.parcels.iloc[int(self.rng.integers(len(w.parcels)))]["parcel_id"]
            address = w.parcels.loc[w.parcels["parcel_id"] == pid, "address"].iloc[0]
            self.request_ids = uuid.UUID(int=(self.request_ids.int * 6364136223846793005 + 1442695040888963407) % 2 ** 128)
            req = dict(request_id=str(self.request_ids), address=address, **contact(self.rng))
            crm.handle_web_request(self.conn, engine, req, day, known_by, self.client, rng=self.rng)
            if (future is not None and self.client is not None and pid not in self.win_parcels
                    and self.rng.random() < WIN_SHARE):
                self.win_parcels.add(pid)
                deal = self.conn.execute("SELECT deal_id FROM web_requests WHERE request_id = %s",
                                         (req["request_id"],)).fetchone()["deal_id"]
                if deal:
                    self.pending_wins.append((future["sale_date"], int(deal), float(future["price"])))

    def wins_month(self, m: date) -> None:
        due = [x for x in self.pending_wins if month_start(x[0]) == m]
        self.pending_wins = [x for x in self.pending_wins if month_start(x[0]) != m]
        for won_on, deal_id, price in sorted(due):
            deal = self.client.mark_won(deal_id, price, f"{won_on} 15:00:00")
            if self.inline:
                # in-process runs have no API listening, so hand the payload to the handler directly
                payload = {"meta": {"action": "change", "entity": "deal", "entity_id": str(deal_id),
                                    "id": f"sim-{deal_id}"}, "data": deal, "previous": {"status": "open"}}
                crm.handle_pipedrive_webhook(self.conn, self.client, payload, won_on)
            c = self.conn.execute("SELECT candidate_id FROM sale_candidates WHERE deal_id = %s AND status = 'pending'",
                                  (deal_id,)).fetchone()
            if c:
                end = V.month_end(m)
                crm.confirm_candidate(self.conn, c["candidate_id"], BROKERS[deal_id % len(BROKERS)],
                                      min(won_on + timedelta(days=3), end))

    # ------------------------------------------------------------------------------------
    def run(self) -> dict:
        cfg, conn, log = self.cfg, self.conn, self.log
        log(f"building synthetic world ({cfg.n_parcels} parcels, {cfg.start} to {cfg.end})")
        self.world = build_world(cfg)
        db.reset(conn)
        ingest.load_static(conn, self.world)
        snap = Snapshot.load(conn)
        months = months_between(cfg.start, cfg.end)
        launch = month_start(cfg.launch)
        pre = launch - timedelta(days=1)
        for m in months:
            if m >= launch:
                break
            self.deliver(m, snap)
        log(f"ingested history to {pre}")

        # walk-forward backtest over the year before launch, one quarter at a time
        bt_start = date(pre.year, 1, 1) if pre.month == 12 else month_start(pre - timedelta(days=365))
        q = bt_start
        while q <= pre:
            known = q - timedelta(days=1)
            idx_q = I.fit_all(ingest.sales_frame(conn, known), cfg.start, known)
            m_q = M.train(snap, ingest.sales_frame(conn, known), idx_q, known)
            M.save(conn, m_q, f"backtest-{known:%Y-%m}", "retired")
            q_end = min(V.month_end(month_start(q + timedelta(days=80))), pre)
            eng = V.Engine(snap, m_q, idx_q, 0, C.HAND_WEIGHTS)
            for m in months_between(q, q_end):
                new = ingest.sales_frame(conn, V.month_end(m), since=m)
                self.score(eng, new, known, "backtest", m)
            q = q_end + timedelta(days=1)
        idx = I.fit_all(ingest.sales_frame(conn, pre), cfg.start, pre)
        I.save(conn, idx)
        cal = V.calibrate(self.all_scores(), launch)
        V.save_calibration(conn, cal, pre)
        hand_id = R.ensure_hand_ranker(conn, pre)
        launch_model = M.train(snap, ingest.sales_frame(conn, pre), idx, pre)
        M.save(conn, launch_model, f"avm-{pre:%Y-%m}", "champion", promoted_on=launch)
        log(f"launch model {launch_model.name} trained on {launch_model.n_train} sales")
        frozen = V.Engine(snap, launch_model, idx, hand_id, C.HAND_WEIGHTS, dict(cal))
        live = V.Engine(snap, launch_model, idx, hand_id, C.HAND_WEIGHTS, cal)
        champion, challenger = launch_model, None
        labels_at_fit = 0

        for m in [x for x in months if x >= launch]:
            known_prev = m - timedelta(days=1)
            me = V.month_end(m)
            self.web_month(live, m, known_prev)
            self.workbench_month(live, m, known_prev)
            if self.client is not None:
                self.wins_month(m)
            batches = self.deliver(m, snap)
            new = ingest.sales_frame(conn, me, since=m)
            champ_rows = self.score(live, new, known_prev, "champion", m)
            self.score(frozen, new, known_prev, "frozen", m)
            live_id = champion.model_id
            decision, reason, ch_md = "none", "no challenger yet", None
            cm = mdape(champ_rows["actual"], champ_rows["value"]) if len(champ_rows) else None
            if challenger is not None:
                shadow = V.Engine(snap, challenger, live.index, live.ranker_id, live.ranker_weights, live.calib)
                ch_rows = self.score(shadow, new, known_prev, "challenger", m)
                ch_md = mdape(ch_rows["actual"], ch_rows["value"])
                if ch_md <= cm + PROMOTE_TOLERANCE:
                    decision, reason = "promoted", f"median error {ch_md:.1%} vs {cm:.1%} for the live model"
                    conn.execute("UPDATE models SET status = 'retired' WHERE model_id = %s", (champion.model_id,))
                    conn.execute("UPDATE models SET status = 'champion', promoted_on = %s WHERE model_id = %s",
                                 (me, challenger.model_id))
                    champion = challenger
                else:
                    decision, reason = "held back", (f"median error {ch_md:.1%} vs {cm:.1%} for the live model, "
                                                     f"more than a point worse")
                    conn.execute("UPDATE models SET status = 'rejected' WHERE model_id = %s", (challenger.model_id,))
            q_batches = [b for b in batches if b["status"] == "quarantined"]
            # month-end refits
            sales_now = ingest.sales_frame(conn, me)
            idx = I.fit_all(sales_now, cfg.start, me)
            I.save(conn, idx)
            cal = V.calibrate(self.all_scores(), date(me.year + (me.month == 12), me.month % 12 + 1, 1))
            V.save_calibration(conn, cal, me)
            labels = R.labels_from_db(conn)
            if len(labels) - labels_at_fit >= R.MIN_NEW_LABELS:
                w = R.fit(labels)
                rid = R.save(conn, w, me, len(labels))
                live.ranker_id, live.ranker_weights = rid, w
                labels_at_fit = len(labels)
            nxt_model = M.train(snap, sales_now, idx, me)
            M.save(conn, nxt_model, f"avm-{me:%Y-%m}", "challenger")
            conn.execute(
                "INSERT INTO retrain_runs (month, champion_id, challenger_id, champion_mdape, challenger_mdape, n_sales, "
                "decision, reason, new_challenger_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (m, live_id, challenger.model_id if challenger is not None else None, cm, ch_md, len(new), decision,
                 reason + (f"; quarantined {q_batches[0]['batch_id']}" if q_batches else ""), nxt_model.model_id))
            challenger = nxt_model
            live.model, live.index, live.calib = champion, idx, cal
            log(f"{m:%Y-%m}: {len(new)} new sales, live {cm:.1%}" + (f", challenger {ch_md:.1%} -> {decision}" if ch_md else "")
                + (f", quarantined {q_batches[0]['batch_id']}" if q_batches else ""))
        conn.execute("ANALYZE")
        return {"months": len([x for x in months if x >= launch]), "champion": champion.name}


def seed(cfg: WorldConfig, client=None, inline_webhooks: bool = True, log=print) -> dict:
    with db.connect() as conn:
        return Sim(conn, cfg, client, inline_webhooks, log).run()
