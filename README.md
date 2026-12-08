# Commercial property AVM

An automated valuation model for commercial property. It finds the comparable sales a broker would pick, values any industrial, multifamily, retail or office property with an 80% range, and answers owners who ask for a valuation on the brokerage's website when the comparables can support a number. Every website request becomes a Pipedrive deal, whether or not a number was shown. Each month the system scores that month's new sales before anything trains on them, refits its price index and its comparable ranker, and lets a retrained model go live only after a month in shadow. Won deals come back from Pipedrive by webhook and join the training data once a broker confirms the price.

This is a reference implementation of the architecture behind a platform I built for a commercial real estate brokerage of about 25 brokers working two US metro areas. The production build is under NDA, so a few integrations are abstracted behind adapters: the county deed and assessment feeds are generated, and Pipedrive is a local stand-in that answers the same v2 endpoints and sends the same v2 webhooks. It runs on synthetic data, and every company, place, person, phone number and figure in it is made up.

[![CI](https://github.com/AlexKurinets/commercial-property-avm/actions/workflows/ci.yml/badge.svg)](https://github.com/AlexKurinets/commercial-property-avm/actions/workflows/ci.yml)

![Valuation workbench](docs/screenshots/workbench.png)

## Architecture

```mermaid
flowchart LR
  subgraph sources [Sources]
    D[County deed feeds]
    R[Assessment rolls]
    P[Parcels and zoning]
  end
  D --> I[Ingest<br/>batch check, arm's-length rules,<br/>dedupe against won deals]
  I --> DB[(Postgres + PostGIS)]
  R --> DB
  P --> DB
  DB --> E[Valuation engine<br/>monthly price index, comparables,<br/>LightGBM, blend, conformal range]
  E --> API[FastAPI]
  API --> WB[Brokers' dashboard<br/>Streamlit]
  API --> W[Website widget]
  API --> PD[Pipedrive<br/>person, org, deal, comps note]
  PD -- won-deal webhook --> API
  L[Monthly loop<br/>score new sales first, shadow month,<br/>refit index and ranker] --> DB
```

| Service | What it is | Host port |
|---|---|---|
| `db` | Postgres 16 with PostGIS 3.4 | 5582 |
| `api` | FastAPI: workbench endpoints, public widget endpoint, Pipedrive webhook, the widget itself | 8301 |
| `pipedrive` | Stand-in for the Pipedrive endpoints the system uses | 8302 |
| `seed` | One-shot job that replays the synthetic market from 2016 to November 2026 | |
| `dashboard` | Brokers' dashboard: workbench, accuracy, ranker, website and Pipedrive | 8580 |

## Results on the synthetic market

Figures from a fresh `docker compose up`. From January 2025 to November 2026 the system valued 1,268 new sales before anything trained on them, alongside a frozen copy of the launch model that gets the same data feeds but no refits of its model, index, ranker or calibration. In the synthetic market, values move about −8% a year for industrial, +6% for multifamily, +4% for retail and −12% for office over 2025 and 2026.

| Measured on each month's new sales | Live system | Frozen launch model |
|---|---|---|
| Median absolute error, since launch | 9.8% | 9.9% |
| Within 10% of the sale price, since launch | 51% | 50% |
| Inside the 80% range, since launch | 79% | 78% |
| Office, June to November 2026: median error | 13.6% | 19.5% |
| Office, June to November 2026: median bias | +6.1% | +18.5% |
| Industrial / multifamily median bias, June to November 2026 | +1.1% / +2.7% | +4.9% / −5.7% |

| The rest of the loop | |
|---|---|
| Top-five comparables brokers kept | 67% in January 2025 on the hand-set weights, 74% to 87% every month after the first ranker refit |
| Lower-ranked checks brokers kept | 49% in January 2025, 21% to 42% after the first refit |
| Website requests | 1,378, each one a Pipedrive deal; a range was shown on 65% (55% in the first month) |
| Won deals back into training | 148, each later matched by its county deed, which ingest marked as a duplicate |
| Retrained models | 19 of 22 went live after their shadow month, 3 were held back |
| Feed batches held | county-b, August 2025: 37 records, 84% of them priced under $20,000; loaded when re-sent |

The ablations reproduce the two mistakes the production build made first, on the year before launch (model alone, walk-forward by quarter; "high unused density" means zoning allows at least five times the floor area standing on the lot):

| Variant | Median error | High unused density: median error | Median bias there |
|---|---|---|---|
| Production features, roll known on the sale date | 9.0% | 10.9% | +5.9% |
| Building area only | 10.0% | 16.1% | −9.0% |
| Roll published after the sale | 3.0% | 4.1% | +0.5% |

Where this differs from production, plainly. The synthetic market is cleaner: median error sits near 10% from the first month, where production started near 17% and reached about 11% a year later. Over the whole period the frozen launch model is about as accurate as the live system, because each new assessment roll carries part of the market move into it; the live system's advantage shows in office, where values fell hard, and in staying level elsewhere. Over the last six months the live system's median error in multifamily and retail is higher than the frozen model's (9.4% against 7.8%, 12.9% against 10.6%), and I haven't pinned down why; it's the first thing I'd look at next. The building-area ablation understates the production effect too: here it undervalues high-unused-density properties by 9% at the median, against about 30% in production.

## Design decisions

**The model never sees the calendar.** LightGBM learns index-adjusted log price per sq ft: what a property is worth relative to its asset class's market level on the sale date (`src/avm/model.py`). Trees can't extrapolate a trend, so the market level comes from a separate monthly price index that is cheap to refit with a handful of new sales. A test checks that the same property gets identical features on any two dates within one roll year (`tests/test_valuation.py`).

**The price index follows a steady fall instead of flattening it.** Each asset class gets a hedonic regression with one term per month (`src/avm/index.py`). My first version penalised the change between neighbouring months, which shrinks any steady trend, and its latest month sat months behind a falling office market. The penalty is now on each month's distance from the line through its neighbours, which lets a steady rise or fall through while a thin month still can't swing it, plus a few rounds of Huber reweighting for stray non-market sales.

**Features use only what was known on the valuation date.** A roll published after a sale was set by an assessor who had seen that sale. `Snapshot.assessment_known_at` picks the latest roll published on or before the date, and `features.build` raises `LookaheadError` if a row's roll is dated after it (`src/avm/features.py`). The leaky join is still available to the backtest, which is how the table above reproduces the mistake.

**Land value is a feature, not an afterthought.** Older low-rise buildings on land zoned for far more density sell on what can be built. Lot size, allowed density, buildable area and the share of it already used are in the full feature set; `building_only` drops them, and the ablation shows what that costs on high-unused-density properties.

**Comparables come from PostGIS, ranked by the odds a broker keeps them.** `CANDIDATE_SQL` in `src/avm/comps.py` searches the same asset class over the last 36 months, between a third and three times the subject's size, widening from 1.5 to 3 to 6 km until eight candidates exist, and only sales the system knew about on the valuation date. A logistic ranker scores each one; its starting weights are appraiser rules (nearest similar-size sale first) and it is refit on brokers' keep and drop clicks once 200 new labels exist (`src/avm/ranker.py`). Each comp's price per sq ft is moved to the valuation date with the index and adjusted to the subject with the index regression's size, age, density and submarket coefficients. The comparable estimate is the score-weighted median of the top five.

**Every list carries two lower-ranked comparables.** Brokers only click on what they see, so a ranker trained on the top eight learns which of those to drop and never which sale it buried. Two candidates from further down are added to each list, marked as such, and their clicks are labels like any other.

**Blend by recent error, range by conformal calibration.** The model and comparable estimates are blended in log space, weighted per asset class by each one's median error over the last six months of out-of-sample scores (`src/avm/valuation.py`). The 80% range is normalised split conformal: recent out-of-sample errors are divided by each property's difficulty, sqrt(0.08² + comp spread²), and the 10th and 90th percentiles per class are scaled back by the new property's difficulty. A property whose comparables agree gets a narrower range. Classes with fewer than 40 recent scores fall back to quantiles pooled across classes.

**The website shows a number only when it can stand behind it.** A range is shown with at least three comparables scoring 0.5 or more and a range within plus or minus 25%; otherwise the owner is told a broker will call. Either way a Pipedrive deal is created, with the estimate in custom fields and the comparables in a note.

**A request reaches Pipedrive exactly once.** The widget generates a request ID and keeps it in `sessionStorage`, so a double click or a retry arrives as the same request (`web/valuation-widget.js`). The API stores the request under that ID before anything else and replies from the stored row on a repeat. The Pipedrive sync runs after the response, and before creating a deal it searches for one already carrying the request ID, which covers a crash between Pipedrive accepting a deal and our row recording it (`src/avm/crm.py`). Failed syncs are retried by `avm crm-sync`; 429 and 5xx responses back off and honour `Retry-After` (`src/avm/pipedrive.py`).

**Won deals become training data only after a broker confirms them.** The webhook handler is idempotent on the event ID, reads the sale price from the deal itself because v2 webhook payloads don't promise custom field values, and files a sale candidate. A broker confirms it, and the county deed for the same sale, arriving weeks later, is marked as its duplicate at ingest. A second deal describing a sale already in the data is linked to it rather than added again.

**A retrained model earns its place in shadow.** At each month-end the live model, last month's challenger and the frozen launch model all score the month's new sales. The challenger goes live unless its median error is more than a point worse than the live model's, since a month of about 55 sales can't separate two models closer than that (`src/avm/simulate.py`). Every valuation stores the model, ranker, index fit and calibration it used.

**Bad feed batches are held, not silently dropped.** Arm's-length rules exclude nominal prices, partial interests, quitclaim deeds, related parties (a distinctive name shared by buyer and seller), portfolio sales (one buyer, one date, several parcels, also across batches) and prices far from the assessment (`src/avm/cleaning.py`). Before those rules run, a batch whose share of sub-$20,000 prices is far above normal is held whole, because the usual cause is a feed sending prices in thousands; the synthetic county-b feed does exactly that in August 2025 and re-sends a month later.

## Running it

You need Docker. The first start builds the image and replays the synthetic market month by month, about 15 minutes.

```bash
docker compose up -d --build --wait --wait-timeout 1800
```

Then open:

- Brokers' dashboard: http://localhost:8580
- Website widget on a demo host page: http://localhost:8301/widget/
- API docs: http://localhost:8301/docs
- Pipedrive stand-in: http://localhost:8302/health

Every host port can be overridden (`AVM_DB_PORT`, `AVM_API_PORT`, `AVM_PIPEDRIVE_PORT`, `AVM_DASHBOARD_PORT`). For a four-minute version on a smaller world, run `AVM_WORLD=small AVM_TODAY=2025-06-30 docker compose up -d --build --wait`. The seed skips itself on later starts; `docker compose run --rm seed python -m avm.cli seed --force` rebuilds it.

### Using it

```bash
# value a property with the live model (the dashboard's workbench does the same)
curl -s -H 'X-Api-Key: dev-broker-key' 'http://localhost:8301/v1/parcels?q=Foundry&limit=3'
curl -s -H 'X-Api-Key: dev-broker-key' -H 'content-type: application/json' \
     -d '{"parcel_id": "P100006"}' http://localhost:8301/v1/valuations

# what the website widget sends; repeat it and you get the same answer and still one deal
curl -s -H 'content-type: application/json' http://localhost:8301/public/estimate -d '{
  "request_id": "6f1c2b2e-6a51-4d8e-9a0e-3b1f8c2d7e41", "contact_name": "Riley Prewitt",
  "email": "riley.prewitt@example.com", "phone": "555-0117", "company": "Galloway Partners LP",
  "address": "<an address from the parcel search>"}'

# command line inside the stack
docker compose exec api python -m avm.cli value P100006
docker compose exec api python -m avm.cli backtest     # the three ablations
docker compose exec api python -m avm.cli crm-sync     # retry requests that failed to reach Pipedrive
docker compose exec api python -m avm.smoke_won_deal <request_id>   # win that deal and follow it into training
```

`scripts/smoke.sh` runs every command above against a running stack, and CI runs it on every push.

### Without Docker

Python 3.12 or later and a Postgres with PostGIS:

```bash
pip install -r requirements.txt
export PYTHONPATH=src:.
export AVM_DATABASE_URL=postgresql://avm:avm@localhost:5582/avm
python -m avm.cli seed --world small    # needs the Pipedrive stand-in: uvicorn mockpipedrive.app:app --port 8302
uvicorn avm.api:app --port 8301
streamlit run dashboard/app.py
```

## Tests

```bash
export TEST_DATABASE_URL=postgresql://avm:avm@localhost:5583/avm_test   # a throwaway database; the suite drops its tables
python -m pytest -q
```

48 tests run against a real PostGIS database seeded once per session with a small world (2,000 parcels, six live months). They cover the arm's-length rules and the batch check; the price index against the generator's true index and against a cluster of non-market sales; features carrying no calendar time and no roll published after the valuation date; the comparable search (class, window, size band, radius widening, nothing the system didn't know yet); the time adjustment; the publish rule and the conformal calibration; range coverage on the live months; that every live score is out of sample; the retraining runs and the held batch; the ranker learning from simulated clicks; Pipedrive idempotency through retries, an outage and a crash between deal creation and our write; won deals into sales, duplicate deals and the later deed; the API's auth, validation, rate limit, CORS and webhook auth; and every dashboard page rendering. CI runs the suite against a `postgis/postgis:16-3.4` service, then brings the whole Compose stack up on the small world and runs `scripts/smoke.sh`.

## Layout

```
src/avm/
  synth.py        synthetic market: parcels, true values, deeds, assessment rolls (the only module that knows the truth)
  cleaning.py     batch check and arm's-length rules
  ingest.py       loads parcels and rolls, ingests deed batches, dedupes against broker-confirmed sales
  index.py        monthly hedonic price index per asset class
  features.py     model features as known on the valuation date
  model.py        LightGBM on index-adjusted price per sq ft
  comps.py        PostGIS candidates, ranker scores, adjustments, comparable estimate
  ranker.py       logistic ranker refit on broker clicks
  valuation.py    blend, conformal range, publish rule, the live engine
  simulate.py     the month-by-month replay that seeds the system
  backtest.py     walk-forward ablations
  pipedrive.py    Pipedrive v2 client
  crm.py          website requests to Pipedrive, won deals back to sales
  api.py          FastAPI app
  cli.py          avm seed | backtest | crm-sync | value
mockpipedrive/    the Pipedrive stand-in
dashboard/        Streamlit dashboard
web/              website widget and demo host page
db/schema.sql     schema
scripts/smoke.sh  runs every README command against a running stack
```

## What is deliberately left out

- Real county feeds, a licensed transaction feed and geocoding. Addresses here match parcels exactly; a real deployment needs a geocoder with fuzzy matching.
- An income approach. The synthetic market has no rents or NOI, so valuations here are sales comparison and model only.
- Broker sign-in. The workbench uses one API key; a real deployment sits behind single sign-on.
- A live Pipedrive account. The client is written against the v2 endpoints and tested against the stand-in; it hasn't been run against a real account in this repo.
- Hyperparameter search. The LightGBM settings are fixed and modest; the gains here came from features, the index and the comparables, not from tuning.

## License

MIT, Alex Kurinets.
