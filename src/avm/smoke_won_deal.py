"""Smoke step: mark a website request's Pipedrive deal won and follow it into the sales table.

python -m avm.smoke_won_deal <request_id>

The deal is marked won through the Pipedrive API, Pipedrive (here, the mock) posts the v2
webhook to the API, the API files a sale candidate, and a broker confirms it through the API.
"""
import sys
import time

import httpx

from . import db
from .config import settings
from .pipedrive import PipedriveClient


def main(request_id: str) -> int:
    s = settings()
    with db.connect() as conn:
        w = conn.execute("SELECT deal_id, valuation_id FROM web_requests WHERE request_id = %s", (request_id,)).fetchone()
        if not w or not w["deal_id"]:
            print("request has no Pipedrive deal yet")
            return 1
        v = conn.execute("SELECT value FROM valuations WHERE valuation_id = %s", (w["valuation_id"],)).fetchone()
        price = round(float(v["value"]) * 1.03, -3) if v else 2_000_000
        PipedriveClient(s.pipedrive_base_url, s.pipedrive_api_token).mark_won(w["deal_id"], price, f"{s.today} 15:00:00")
        for _ in range(50):
            c = conn.execute("SELECT candidate_id FROM sale_candidates WHERE deal_id = %s AND status = 'pending'",
                             (w["deal_id"],)).fetchone()
            if c:
                break
            time.sleep(0.1)
        else:
            print("no candidate arrived from the webhook")
            return 1
    r = httpx.post(f"{s.public_api_url}/v1/sale-candidates/{c['candidate_id']}/confirm", json={"broker": "broker-smoke"},
                   headers={"X-Api-Key": s.broker_api_key}, timeout=10)
    r.raise_for_status()
    print(f"deal {w['deal_id']} won at ${price:,.0f}: confirmed sale {r.json()['sale_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
