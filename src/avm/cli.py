"""Command line: seed, backtest, crm-sync, value."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, timedelta

from . import backtest, crm, db
from .config import settings
from .features import Snapshot
from .pipedrive import PipedriveClient
from .synth import SMALL_WORLD, TEST_WORLD, WorldConfig, months_between

WORLDS = {"full": WorldConfig(), "small": SMALL_WORLD, "test": TEST_WORLD}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def seeded(conn, cfg: WorldConfig) -> bool:
    if not conn.execute("SELECT to_regclass('public.retrain_runs') IS NOT NULL AS ok").fetchone()["ok"]:
        return False
    live_months = len([m for m in months_between(cfg.start, cfg.end) if m >= cfg.launch])
    n = conn.execute("SELECT count(*) AS n FROM retrain_runs").fetchone()["n"]
    ab = conn.execute("SELECT count(*) AS n FROM ablations").fetchone()["n"]
    return n == live_months and ab == len(backtest.VARIANTS)


def cmd_seed(args) -> int:
    from .simulate import Sim
    s = settings()
    cfg = WORLDS[args.world or s.world]
    with db.connect() as conn:
        if not args.force and seeded(conn, cfg):
            log("already seeded; pass --force to rebuild")
            return 0
        client = PipedriveClient(s.pipedrive_base_url, s.pipedrive_api_token)
        hook = client.subscribe_webhook(f"{s.public_api_url}/webhooks/pipedrive", s.webhook_user, s.webhook_password)
        log(f"Pipedrive webhook subscription {hook} -> {s.public_api_url}/webhooks/pipedrive")
        out = Sim(conn, cfg, client, deliver_webhooks_inline=False, log=log).run()
        log(f"running ablations over the year before launch")
        cmd_backtest_conn(conn, cfg)
        log(f"seed complete: {json.dumps(out)}")
    return 0


def cmd_backtest_conn(conn, cfg: WorldConfig):
    snap = Snapshot.load(conn)
    end = cfg.launch - timedelta(days=1)
    df = backtest.run(conn, snap, date(end.year, 1, 1) if end.month == 12 else date(end.year - 1, end.month + 1, 1),
                      end, cfg.start)
    backtest.save(conn, df)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return df


def cmd_backtest(args) -> int:
    cfg = WORLDS[args.world or settings().world]
    with db.connect() as conn:
        cmd_backtest_conn(conn, cfg)
    return 0


def cmd_crm_sync(args) -> int:
    s = settings()
    with db.connect() as conn:
        print(json.dumps(crm.retry_failed(conn, PipedriveClient(s.pipedrive_base_url, s.pipedrive_api_token))))
    return 0


def cmd_value(args) -> int:
    import numpy as np

    from .valuation import Engine
    s = settings()
    with db.connect() as conn:
        e = Engine.load_live(conn)
        as_of = date.fromisoformat(args.as_of) if args.as_of else s.today
        v = e.value(conn, args.parcel_id, as_of, s.today, np.random.default_rng(0))
        print(json.dumps({"parcel_id": v.parcel_id, "as_of": str(v.as_of), "value": round(v.value),
                          "low": round(v.low), "high": round(v.high), "model_value": round(v.model_value),
                          "comp_value": round(v.comp_value) if v.comp_value else None, "w_model": round(v.w_model, 2),
                          "n_good_comps": v.n_good, "published": v.published, "reason": v.reason}, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="avm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("seed", help="replay the synthetic market and seed every table")
    p.add_argument("--world", choices=list(WORLDS))
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_seed)
    p = sub.add_parser("backtest", help="rerun the feature ablations over the year before launch")
    p.add_argument("--world", choices=list(WORLDS))
    p.set_defaults(fn=cmd_backtest)
    p = sub.add_parser("crm-sync", help="retry website requests that failed to reach Pipedrive")
    p.set_defaults(fn=cmd_crm_sync)
    p = sub.add_parser("value", help="value one parcel with the live model")
    p.add_argument("parcel_id")
    p.add_argument("--as-of")
    p.set_defaults(fn=cmd_value)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
