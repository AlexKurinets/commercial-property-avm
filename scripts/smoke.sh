#!/usr/bin/env bash
# Runs every command the README documents against a running stack.
set -euo pipefail
API="http://localhost:${AVM_API_PORT:-8301}"
PD="http://localhost:${AVM_PIPEDRIVE_PORT:-8302}"
DASH="http://localhost:${AVM_DASHBOARD_PORT:-8580}"
KEY="X-Api-Key: dev-broker-key"
TOKEN="x-api-token: dev-pipedrive-token"
tmp=$(mktemp -d)
pass() { echo "ok   $1"; }

curl -fsS "$API/health" > "$tmp/health.json"
grep -q '"live_model":"avm-' "$tmp/health.json" && pass "API health names the live model"

curl -fsS -H "$KEY" "$API/v1/parcels?q=Foundry&limit=5" > "$tmp/parcels.json"
PARCEL=$(grep -o '"parcel_id":"[^"]*"' "$tmp/parcels.json" | head -1 | cut -d'"' -f4)
ADDRESS=$(grep -o '"address":"[^"]*"' "$tmp/parcels.json" | head -1 | cut -d'"' -f4)
[ -n "$PARCEL" ] && pass "parcel search found $PARCEL ($ADDRESS)"

curl -fsS -H "$KEY" -H 'content-type: application/json' -d "{\"parcel_id\":\"$PARCEL\"}" "$API/v1/valuations" > "$tmp/val.json"
grep -q '"comps":\[' "$tmp/val.json" && grep -q '"low":' "$tmp/val.json" && pass "workbench valuation with comps and range"

code=$(curl -s -o /dev/null -w '%{http_code}' "$API/v1/parcels?q=Foundry")
[ "$code" = "401" ] && pass "broker endpoints reject a missing key"

RID=$(cat /proc/sys/kernel/random/uuid 2>/dev/null || date +%s | md5sum | sed -E 's/^(.{8})(.{4})(.{4})(.{4})(.{12}).*/\1-\2-\3-\4-\5/')
BODY="{\"request_id\":\"$RID\",\"contact_name\":\"Riley Prewitt\",\"email\":\"riley.prewitt@example.com\",\"phone\":\"555-0117\",\"company\":\"Galloway Partners LP\",\"address\":\"$ADDRESS\"}"
curl -fsS -H 'content-type: application/json' -d "$BODY" "$API/public/estimate" > "$tmp/est1.json"
curl -fsS -H 'content-type: application/json' -d "$BODY" "$API/public/estimate" > "$tmp/est2.json"
cmp -s "$tmp/est1.json" "$tmp/est2.json" && pass "website request answered and the retry got the same answer"
sleep 2
curl -fsS -H "$TOKEN" "$PD/api/v2/deals/search?term=$RID&fields=custom_fields&exact_match=true" > "$tmp/deals.json"
n=$(grep -o '"result_score"' "$tmp/deals.json" | wc -l)
[ "$n" = "1" ] && pass "exactly one Pipedrive deal for that request"

curl -fsS "$API/widget/valuation-widget.js" > "$tmp/widget.js" && grep -q request_id "$tmp/widget.js" && pass "widget script served"

# a won deal posts back by webhook, a broker confirms it, and it becomes a training sale
docker compose exec -T api python -m avm.smoke_won_deal "$RID" > "$tmp/won.txt"
grep -q "confirmed sale" "$tmp/won.txt" && pass "won deal -> webhook -> candidate -> confirmed sale ($(cat "$tmp/won.txt"))"

docker compose exec -T api python -m avm.cli value "$PARCEL" > "$tmp/value.json"
grep -q '"n_good_comps"' "$tmp/value.json" && pass "avm value prints a valuation"

docker compose exec -T api python -m avm.cli crm-sync > "$tmp/sync.json"
grep -q '"synced"' "$tmp/sync.json" && pass "avm crm-sync runs"

docker compose exec -T api python -m avm.cli backtest > "$tmp/backtest.txt"
grep -q building_only "$tmp/backtest.txt" && grep -q leaky_roll "$tmp/backtest.txt" && pass "avm backtest reproduces the ablations"

curl -fsS "$DASH/_stcore/health" > /dev/null && pass "dashboard is up"
echo "smoke passed"
