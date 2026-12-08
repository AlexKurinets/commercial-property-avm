"""Synthetic commercial property market.

Everything here is invented: two metro areas, their submarkets, transit stations, parcels,
deed records and assessment rolls. The generator knows each property's true value on every
date, which is what lets the tests check the price index and the valuations against a known
answer. Nothing in the valuation code reads the hidden columns.
"""
from __future__ import annotations

import dataclasses
from datetime import date, timedelta

import numpy as np
import pandas as pd

CLASSES = ["industrial", "multifamily", "retail", "office"]

METROS = {
    "Alder Bay": (0.0, 0.0),
    "Kestrel Valley": (70_000.0, 15_000.0),
}

# name, metro, offset from metro centre (km), class mix (ind, mf, ret, off)
SUBMARKETS = [
    ("Harborfront", "Alder Bay", (0.5, 0.8), (0.05, 0.25, 0.25, 0.45)),
    ("Millbrook", "Alder Bay", (-5.5, 3.0), (0.15, 0.45, 0.30, 0.10)),
    ("North Quay", "Alder Bay", (2.0, 6.5), (0.30, 0.30, 0.20, 0.20)),
    ("Westgate", "Alder Bay", (-7.0, -3.5), (0.35, 0.25, 0.30, 0.10)),
    ("Linden Park", "Alder Bay", (5.5, -2.5), (0.10, 0.50, 0.25, 0.15)),
    ("Foundry District", "Alder Bay", (-1.5, -7.0), (0.70, 0.10, 0.12, 0.08)),
    ("Kestrel Center", "Kestrel Valley", (0.0, 0.5), (0.05, 0.25, 0.25, 0.45)),
    ("Ridgeview", "Kestrel Valley", (4.5, 4.0), (0.10, 0.50, 0.30, 0.10)),
    ("Sawmill Flats", "Kestrel Valley", (-6.0, -2.0), (0.70, 0.10, 0.12, 0.08)),
    ("Eastmoor", "Kestrel Valley", (7.0, -3.0), (0.30, 0.30, 0.25, 0.15)),
    ("Brightwater", "Kestrel Valley", (-3.0, 5.5), (0.15, 0.45, 0.30, 0.10)),
    ("Copper Hill", "Kestrel Valley", (2.5, -6.5), (0.40, 0.25, 0.25, 0.10)),
]

STATION_NAMES = {
    "Alder Bay": ["Gullwing", "Ferry Row", "Tidewater", "Alder Central", "Brickyard", "Lantern", "Orchard Gate", "Pinecrest"],
    "Kestrel Valley": ["Kestrel Main", "Granary", "Bluestem", "Coppergate", "Willow Bend", "Quarry", "Hollins", "Sunfield"],
}

STREETS = ["Foundry", "Harbor", "Mill", "Cedar", "Quarry", "Granite", "Juniper", "Kestrel", "Linden", "Marlow",
           "Orchard", "Pioneer", "Rail", "Sawyer", "Tidewater", "Union", "Vale", "Wharf", "Alder", "Birch",
           "Copper", "Dover", "Elm", "Ferry", "Garnet", "Hawthorn", "Iron", "Larch", "Meridian", "Northgate"]
SUFFIXES = ["St", "Ave", "Rd", "Way", "Blvd", "Dr", "Pl", "Ln"]

FIRMS = ["Northgate", "Ridgeline", "Harrow", "Bellwether", "Calder", "Dunmore", "Everly", "Fenwick", "Galloway",
         "Holloway", "Ironwood", "Juniper", "Kingsley", "Larkspur", "Marlow", "Norcross", "Oakhurst", "Pembrook",
         "Quinlan", "Redfern", "Stanmore", "Thornbury", "Upton", "Varden", "Whitcomb", "Yardley", "Ashby", "Brannock"]
FIRM_SUFFIXES = ["Capital LLC", "Partners LP", "Properties LLC", "Holdings LLC", "Realty Trust", "Investments LLC", "Ventures LP"]
FIRST = ["Dana", "Morgan", "Riley", "Jordan", "Avery", "Casey", "Quinn", "Rowan", "Sasha", "Taylor", "Reese", "Emerson",
         "Hayden", "Jesse", "Kendall", "Logan", "Parker", "Sidney", "Blake", "Drew"]
LAST = ["Whitfield", "Okafor", "Lindqvist", "Marchetti", "Haverford", "Delacroix", "Abernathy", "Castellan", "Prewitt",
        "Ostrander", "Valcourt", "Brennagh", "Fairbanks", "Tolliver", "Ruskin", "Saldana", "Ashgrove", "Kimbrell"]

# 2016 base price per building sq ft for an average property of each class
BASE_PSF = {"industrial": 110.0, "multifamily": 230.0, "retail": 260.0, "office": 280.0}
SIZE_MEDIAN = {"industrial": 28_000, "multifamily": 40_000, "retail": 12_000, "office": 35_000}
SIZE_SIGMA = {"industrial": 0.8, "multifamily": 0.7, "retail": 0.9, "office": 0.9}
SIZE_ELASTICITY = {"industrial": -0.10, "multifamily": -0.06, "retail": -0.12, "office": -0.05}
SALE_RATE = {"industrial": 0.12, "multifamily": 0.10, "retail": 0.10, "office": 0.08}
# Assessors value most commercial property on its current use and credit only part of what the
# zoning would let a buyer build, so the roll lags on redevelopment sites.
ASSESSOR_LAND_WEIGHT = 0.3
NOISE = {"industrial": 0.10, "multifamily": 0.09, "retail": 0.12, "office": 0.14}

# annual log growth by period (start year inclusive) for each class and for land
GROWTH = {
    "industrial": [(2016, 0.07), (2020, 0.15), (2023, -0.06), (2024, 0.01), (2025, -0.08), (2026, -0.04)],
    "multifamily": [(2016, 0.05), (2023, -0.10), (2024, 0.00), (2025, 0.06)],
    "retail": [(2016, 0.02), (2020, -0.05), (2021, 0.03), (2025, 0.04)],
    "office": [(2016, 0.03), (2020, 0.00), (2022, -0.08), (2025, -0.12)],
    "land": [(2016, 0.09), (2022, 0.04), (2023, -0.08), (2024, -0.02), (2025, 0.03)],
}


@dataclasses.dataclass(frozen=True)
class WorldConfig:
    n_parcels: int = 9_000
    start: date = date(2016, 1, 1)
    end: date = date(2026, 11, 30)
    launch: date = date(2025, 1, 1)
    bad_batch_month: date = date(2025, 8, 1)
    seed: int = 7
    web_per_month: int = 60
    workbench_per_month: int = 40


SMALL_WORLD = WorldConfig(n_parcels=2_400, start=date(2019, 1, 1), end=date(2025, 6, 30),
                          launch=date(2024, 7, 1), bad_batch_month=date(2025, 2, 1), seed=11)
# used by the test suite: six live months, light website and workbench traffic
TEST_WORLD = WorldConfig(n_parcels=2_000, start=date(2020, 1, 1), end=date(2024, 12, 31),
                         launch=date(2024, 7, 1), bad_batch_month=date(2024, 10, 1), seed=5,
                         web_per_month=12, workbench_per_month=12)


def month_start(d: date) -> date:
    return date(d.year, d.month, 1)


def months_between(start: date, end: date) -> list[date]:
    out, cur = [], month_start(start)
    while cur <= end:
        out.append(cur)
        cur = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
    return out


def _growth_path(spec, months, rng, noise=0.004):
    rates = []
    for m in months:
        r = [g for (y, g) in spec if y <= m.year][-1]
        rates.append(r / 12.0)
    steps = np.array(rates) + rng.normal(0, noise, len(months))
    steps[0] = 0.0
    return np.cumsum(steps)


@dataclasses.dataclass
class World:
    config: WorldConfig
    submarkets: pd.DataFrame
    stations: pd.DataFrame
    parcels: pd.DataFrame          # public columns only
    hidden: pd.DataFrame           # latent quality and value components, keyed by parcel_id
    true_index: pd.DataFrame       # class, month, log_index (classes plus 'land')
    deeds: pd.DataFrame            # every deed record the feeds will ever deliver, with hidden truth columns
    assessments: pd.DataFrame

    def true_value(self, parcel_ids, when: list[date] | np.ndarray) -> np.ndarray:
        """Market value of each parcel on the matching date (month resolution)."""
        h = self.hidden.loc[list(parcel_ids)]
        months = [month_start(d) for d in when]
        return _value(h, months, self._idx)

    @property
    def _idx(self):
        if not hasattr(self, "_idx_cache"):
            self._idx_cache = {(r.asset_class, r.month): r.log_index for r in self.true_index.itertuples()}
        return self._idx_cache


def _value(h: pd.DataFrame, months: list[date], idx: dict, land_weight: float = 1.0) -> np.ndarray:
    li = np.array([idx[(c, m)] for c, m in zip(h["asset_class"], months)])
    ll = np.array([idx[("land", m)] for m in months])
    improved = np.exp(h["log_improved_2016"].to_numpy() + li)
    land = np.exp(h["log_land_2016"].to_numpy() + ll) * land_weight
    k = 6.0
    return (improved ** k + land ** k) ** (1.0 / k)


def build_world(cfg: WorldConfig = WorldConfig()) -> World:
    rng = np.random.default_rng(cfg.seed)
    months = months_between(cfg.start, cfg.end)

    # geography -----------------------------------------------------------------------------
    sm_rows = []
    for code, (name, metro, (dx, dy), mix) in enumerate(SUBMARKETS):
        cx, cy = METROS[metro]
        sm_rows.append(dict(submarket_id=name.lower().replace(" ", "-"), metro=metro, name=name, code=code,
                            cx=cx + dx * 1000, cy=cy + dy * 1000, mix=np.array(mix),
                            land_psf=float(rng.uniform(14, 40)),
                            effect={c: float(rng.normal(0, 0.18)) for c in CLASSES}))
    sm = pd.DataFrame(sm_rows)

    st_rows = []
    for metro, names in STATION_NAMES.items():
        cx, cy = METROS[metro]
        for i, nm in enumerate(names):
            t = (i / (len(names) - 1)) * 2 - 1
            st_rows.append(dict(station_id=f"st-{nm.lower().replace(' ', '-')}", metro=metro, name=nm,
                                x=cx + t * 8500, y=cy + t * 3200 + 1500 * (1 - t * t)))
    st = pd.DataFrame(st_rows)

    # parcels -------------------------------------------------------------------------------
    n = cfg.n_parcels
    sm_idx = rng.integers(0, len(sm), n)
    cls = np.array([rng.choice(CLASSES, p=sm.loc[i, "mix"]) for i in sm_idx])
    x = sm.loc[sm_idx, "cx"].to_numpy() + rng.normal(0, 1700, n)
    y = sm.loc[sm_idx, "cy"].to_numpy() + rng.normal(0, 1700, n)
    metro = sm.loc[sm_idx, "metro"].to_numpy()
    dist = np.full(n, np.inf)
    for s in st.itertuples():
        same = metro == s.metro
        d = np.hypot(x - s.x, y - s.y)
        dist = np.where(same, np.minimum(dist, d), dist)
    dist = np.round(dist).astype(int)

    bsf = np.empty(n)
    built_far = np.empty(n)
    zoning_far = np.empty(n)
    year_built = np.empty(n, dtype=int)
    zcode = np.empty(n, dtype=object)
    near = dist < 1200
    for c in CLASSES:
        m = cls == c
        k = m.sum()
        bsf[m] = np.clip(SIZE_MEDIAN[c] * np.exp(rng.normal(0, SIZE_SIGMA[c], k)), 2_000, 600_000)
        if c == "industrial":
            built_far[m] = rng.uniform(0.3, 0.6, k)
            zoning_far[m] = rng.uniform(0.6, 1.0, k)
            zcode[m] = rng.choice(["I-1", "I-2", "M-2"], k)
            year_built[m] = rng.integers(1955, 2021, k)
        elif c == "multifamily":
            built_far[m] = rng.uniform(0.8, 2.5, k)
            zoning_far[m] = built_far[m] * rng.uniform(1.0, 1.4, k)
            zcode[m] = rng.choice(["RM-3", "RM-4"], k)
            year_built[m] = rng.integers(1955, 2023, k)
        elif c == "retail":
            built_far[m] = rng.uniform(0.2, 0.5, k)
            zoning_far[m] = rng.uniform(1.0, 2.0, k)
            zcode[m] = rng.choice(["C-1", "C-2"], k)
            year_built[m] = rng.integers(1955, 2022, k)
        else:
            built_far[m] = rng.uniform(0.8, 4.0, k)
            zoning_far[m] = built_far[m] * rng.uniform(1.0, 1.3, k)
            zcode[m] = rng.choice(["C-3", "CD-1"], k)
            year_built[m] = rng.integers(1960, 2023, k)
    # station-area upzoning: older, low-density properties near a station allowed far more density
    upz = near & (rng.random(n) < np.where(cls == "industrial", 0.40, np.where(cls == "office", 0.25, 0.50)))
    zoning_far[upz] = np.maximum(zoning_far[upz], rng.uniform(3.0, 5.0, upz.sum()))
    zcode[upz] = "MU-4"
    year_built[upz] = np.minimum(year_built[upz], rng.integers(1955, 1990, upz.sum()))
    lot = bsf / built_far

    quality = rng.normal(0, 1, n)
    eff = np.array([sm.loc[i, "effect"][c] for i, c in zip(sm_idx, cls)])
    base = np.array([np.log(BASE_PSF[c]) for c in cls])
    el = np.array([SIZE_ELASTICITY[c] for c in cls])
    size_term = el * np.log(bsf / np.array([SIZE_MEDIAN[c] for c in cls]))
    age2016 = np.clip(2016 - year_built, 0, 60)
    station_term = np.where(cls == "industrial", 0.0, 0.12 * np.exp(-dist / 600.0))
    log_improved_psf = base + eff + size_term - 0.006 * age2016 + station_term + 0.15 * quality
    log_improved = log_improved_psf + np.log(bsf)
    land_psf = sm.loc[sm_idx, "land_psf"].to_numpy() * (1 + 0.35 * np.exp(-dist / 700.0))
    log_land = np.log(land_psf * lot * zoning_far * 0.9)

    street = rng.choice(STREETS, n)
    suffix = rng.choice(SUFFIXES, n)
    numbers = rng.integers(100, 9900, n)
    addresses, seen = [], set()
    for i in range(n):
        a = f"{numbers[i]} {street[i]} {suffix[i]}, {sm.loc[sm_idx[i], 'name']}"
        while a in seen:
            numbers[i] += 2
            a = f"{numbers[i]} {street[i]} {suffix[i]}, {sm.loc[sm_idx[i], 'name']}"
        seen.add(a)
        addresses.append(a)

    pid = np.array([f"P{100000 + i}" for i in range(n)])
    parcels = pd.DataFrame(dict(
        parcel_id=pid, address=addresses, metro=metro, submarket_id=sm.loc[sm_idx, "submarket_id"].to_numpy(),
        asset_class=cls, lot_sf=np.round(lot).astype(int), building_sf=np.round(bsf).astype(int),
        year_built=year_built, zoning_code=zcode, zoning_far=np.round(zoning_far, 2), dist_station_m=dist,
        x=np.round(x, 1), y=np.round(y, 1)))
    hidden = pd.DataFrame(dict(parcel_id=pid, asset_class=cls, quality=quality,
                               log_improved_2016=log_improved, log_land_2016=log_land,
                               land_driven_2016=log_land > log_improved)).set_index("parcel_id")

    # true price index ------------------------------------------------------------------------
    idx_rows = []
    for c in CLASSES + ["land"]:
        path = _growth_path(GROWTH[c], months, rng)
        idx_rows += [dict(asset_class=c, month=m, log_index=float(v)) for m, v in zip(months, path)]
    true_index = pd.DataFrame(idx_rows)
    idx = {(r.asset_class, r.month): r.log_index for r in true_index.itertuples()}

    # transfers -------------------------------------------------------------------------------
    rows = []
    rate = np.array([SALE_RATE[c] for c in cls])
    for i in range(n):
        t = cfg.start + timedelta(days=int(rng.exponential(365 / rate[i])))
        while t <= cfg.end:
            rows.append((i, t))
            t = t + timedelta(days=365 + int(rng.exponential(365 / rate[i])))
    tr = pd.DataFrame(rows, columns=["i", "sale_date"]).sort_values(["sale_date", "i"]).reset_index(drop=True)
    tr["parcel_id"] = pid[tr["i"]]
    tr["asset_class"] = cls[tr["i"]]
    tr["true_value"] = _value(hidden.loc[tr["parcel_id"]], [month_start(d) for d in tr["sale_date"]], idx)
    sig = np.array([NOISE[c] for c in tr["asset_class"]])
    tr["arm_price"] = tr["true_value"] * np.exp(rng.normal(0, sig))

    m = len(tr)
    kind = np.where(rng.random(m) < 0.20, rng.choice(["nominal", "related", "portfolio", "partial"], m,
                                                       p=[0.30, 0.40, 0.12, 0.18]), "arms_length")
    price = tr["arm_price"].to_numpy().copy()
    deed_type = np.where(rng.random(m) < 0.7, "warranty", "special warranty").astype(object)
    remarks = np.full(m, "", dtype=object)

    def firm():
        return f"{rng.choice(FIRMS)} {rng.choice(FIRM_SUFFIXES)}"

    buyers = np.array([firm() for _ in range(m)], dtype=object)
    sellers = np.array([firm() for _ in range(m)], dtype=object)
    for j in range(m):
        if buyers[j].split()[0] == sellers[j].split()[0]:
            sellers[j] = f"{FIRMS[(FIRMS.index(sellers[j].split()[0]) + 5) % len(FIRMS)]} {rng.choice(FIRM_SUFFIXES)}"
    nom = kind == "nominal"
    price[nom] = rng.choice([1, 10, 100], nom.sum())
    deed_type[nom & (rng.random(m) < 0.5)] = "quitclaim"
    rel = kind == "related"
    price[rel] = tr["true_value"].to_numpy()[rel] * rng.uniform(0.4, 0.95, rel.sum())
    for j in np.where(rel)[0]:
        fam = sellers[j].split()[0]
        if rng.random() < 0.8:
            buyers[j] = f"{fam} Family {rng.choice(['Holdings LLC', 'Trust', 'Properties LLC'])}"
        if rng.random() < 0.4:
            deed_type[j] = "quitclaim"
    par = kind == "partial"
    share = rng.choice([0.25, 0.5], m)
    price[par] = tr["true_value"].to_numpy()[par] * share[par]
    for j in np.where(par)[0]:
        remarks[j] = f"undivided {int(share[j] * 100)}% interest"

    deeds = tr.assign(kind=kind, price=np.round(price), deed_type=deed_type, buyer=buyers, seller=sellers,
                      remarks=remarks, group=np.where(kind == "portfolio", np.arange(m), -1))
    # portfolio sales: the same buyer takes 2-4 more parcels in the same metro on the same day,
    # and the county records an allocated price on each
    extra = []
    for j in np.where(kind == "portfolio")[0]:
        row = deeds.iloc[j]
        same_metro = np.where(metro == metro[row["i"]])[0]
        for k in rng.choice(same_metro, int(rng.integers(1, 4)), replace=False):
            tv = float(_value(hidden.loc[[pid[k]]], [month_start(row["sale_date"])], idx)[0])
            extra.append(dict(i=k, sale_date=row["sale_date"], parcel_id=pid[k], asset_class=cls[k], true_value=tv,
                              arm_price=tv, kind="portfolio", price=round(tv * rng.uniform(0.5, 1.6)),
                              deed_type=row["deed_type"], buyer=row["buyer"], seller=row["seller"], remarks="",
                              group=j))
        deeds.at[deeds.index[j], "price"] = round(row["true_value"] * rng.uniform(0.5, 1.6))
    deeds = pd.concat([deeds, pd.DataFrame(extra)], ignore_index=True)

    lag = 12 + rng.gamma(2.0, 14.0, len(deeds)).astype(int)
    deeds["recorded_date"] = [d + timedelta(days=int(g)) for d, g in zip(deeds["sale_date"], lag)]
    # a portfolio's deeds are recorded together, on the date the lead deed was recorded
    lead = deeds.loc[(deeds.index < m) & (deeds["group"] >= 0)].set_index("group")["recorded_date"]
    grp = deeds["group"] >= 0
    deeds.loc[grp, "recorded_date"] = deeds.loc[grp, "group"].map(lead).to_numpy()
    deeds = deeds[deeds["recorded_date"] <= cfg.end].copy()
    deeds["feed"] = np.where(metro[deeds["i"]] == "Alder Bay", "county-a", "county-b")
    deeds = deeds.sort_values(["recorded_date", "parcel_id"]).reset_index(drop=True)
    deeds["record_id"] = [f"D{1000000 + k}" for k in range(len(deeds))]
    deeds["batch_id"] = [f"{f}-{d:%Y-%m}" for f, d in zip(deeds["feed"], deeds["recorded_date"])]

    # assessment rolls ----------------------------------------------------------------------
    arm = deeds[deeds["kind"] == "arms_length"]
    ass_rows = []
    pos = {p: k for k, p in enumerate(pid)}
    for yr in range(cfg.start.year, cfg.end.year + 1):
        vdate = date(yr - 1, 7, 1)
        vm = month_start(vdate)
        if (cls[0], vm) not in idx:
            vm = months[0]
        base_val = _value(hidden, [vm] * n, idx, land_weight=ASSESSOR_LAND_WEIGHT)
        assessed = base_val * np.exp(rng.normal(-0.04, 0.10, n))
        # a sale near the valuation date pulls the roll towards the sale price
        win = arm[(arm["sale_date"] > vdate - timedelta(days=365)) & (arm["sale_date"] <= vdate + timedelta(days=150))]
        win = win.drop_duplicates("parcel_id", keep="last")
        for r in win.itertuples():
            k = pos[r.parcel_id]
            adj = r.price * np.exp(idx[(cls[k], vm)] - idx[(cls[k], month_start(r.sale_date))])
            assessed[k] = np.exp(0.8 * np.log(adj) + 0.2 * np.log(assessed[k]))
        ass_rows.append(pd.DataFrame(dict(parcel_id=pid, roll_year=yr, valuation_date=vdate,
                                          published_on=date(yr, 1, 1), assessed_value=np.round(assessed, -3))))
    assessments = pd.concat(ass_rows, ignore_index=True)

    return World(cfg, sm.drop(columns=["mix", "effect"]), st, parcels, hidden, true_index, deeds, assessments)


def bad_batch(deeds: pd.DataFrame, cfg: WorldConfig) -> tuple[str, pd.DataFrame]:
    """The feed error used in the simulation: county-b delivers one month with prices in thousands."""
    bid = f"county-b-{cfg.bad_batch_month:%Y-%m}"
    b = deeds[deeds["batch_id"] == bid].copy()
    b["price"] = np.round(b["price"] / 1000.0)
    return bid, b


def contact(rng: np.random.Generator) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    nn = int(rng.integers(0, 100))
    return dict(contact_name=f"{first} {last}", email=f"{first.lower()}.{last.lower()}@example.com",
                phone=f"555-01{nn:02d}", company=f"{rng.choice(FIRMS)} {rng.choice(FIRM_SUFFIXES)}")
