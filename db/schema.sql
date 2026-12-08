-- Commercial property AVM schema. Coordinates are planar metres on a local grid (SRID 0).
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS submarkets (
    submarket_id  text PRIMARY KEY,
    metro         text NOT NULL,
    name          text NOT NULL,
    code          int  NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS stations (
    station_id  text PRIMARY KEY,
    metro       text NOT NULL,
    name        text NOT NULL,
    geom        geometry(Point, 0) NOT NULL
);

CREATE TABLE IF NOT EXISTS parcels (
    parcel_id       text PRIMARY KEY,
    address         text NOT NULL UNIQUE,
    metro           text NOT NULL,
    submarket_id    text NOT NULL REFERENCES submarkets,
    asset_class     text NOT NULL CHECK (asset_class IN ('industrial','multifamily','retail','office')),
    lot_sf          int  NOT NULL,
    building_sf     int  NOT NULL,
    year_built      int  NOT NULL,
    zoning_code     text NOT NULL,
    zoning_far      numeric(4,2) NOT NULL,
    dist_station_m  int  NOT NULL,
    geom            geometry(Point, 0) NOT NULL
);
CREATE INDEX IF NOT EXISTS parcels_geom_idx ON parcels USING gist (geom);
CREATE INDEX IF NOT EXISTS parcels_class_idx ON parcels (asset_class);

-- One row per parcel per yearly roll. A roll is published on 1 January and values the
-- property as of 1 July of the year before.
CREATE TABLE IF NOT EXISTS assessments (
    parcel_id       text NOT NULL REFERENCES parcels,
    roll_year       int  NOT NULL,
    valuation_date  date NOT NULL,
    published_on    date NOT NULL,
    assessed_value  numeric(14,0) NOT NULL,
    PRIMARY KEY (parcel_id, roll_year)
);

-- Raw deed records exactly as the county feeds deliver them.
CREATE TABLE IF NOT EXISTS deed_records (
    record_id      text PRIMARY KEY,
    batch_id       text NOT NULL,
    feed           text NOT NULL,
    parcel_id      text NOT NULL REFERENCES parcels,
    sale_date      date NOT NULL,
    recorded_date  date NOT NULL,
    price          numeric(14,0) NOT NULL,
    deed_type      text NOT NULL,
    buyer          text NOT NULL,
    seller         text NOT NULL,
    remarks        text NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS deed_records_recorded_idx ON deed_records (recorded_date);

CREATE TABLE IF NOT EXISTS ingest_batches (
    batch_id     text PRIMARY KEY,
    feed         text NOT NULL,
    month        date NOT NULL,
    rows         int  NOT NULL,
    status       text NOT NULL CHECK (status IN ('loaded','quarantined')),
    reason       text NOT NULL DEFAULT '',
    checked_at   timestamptz NOT NULL DEFAULT now()
);

-- Every transfer the model could learn from, with the rule that kept or excluded it.
-- available_on is the date the system first knew about the sale (deed recorded or broker confirmed).
CREATE TABLE IF NOT EXISTS sales (
    sale_id           bigserial PRIMARY KEY,
    parcel_id         text NOT NULL REFERENCES parcels,
    sale_date         date NOT NULL,
    available_on      date NOT NULL,
    price             numeric(14,0) NOT NULL,
    source            text NOT NULL CHECK (source IN ('deed','crm')),
    record_id         text UNIQUE REFERENCES deed_records,
    crm_deal_id       bigint,
    arms_length       boolean NOT NULL,
    exclusion_reason  text NOT NULL DEFAULT '',
    duplicate_of      bigint REFERENCES sales
);
CREATE INDEX IF NOT EXISTS sales_parcel_idx ON sales (parcel_id, sale_date);
CREATE INDEX IF NOT EXISTS sales_available_idx ON sales (available_on);

-- Monthly price index per asset class. Each refit is kept, so any past valuation can be reproduced.
CREATE TABLE IF NOT EXISTS index_fits (
    fit_id        bigserial PRIMARY KEY,
    asset_class   text NOT NULL,
    fitted_on     date NOT NULL,
    n_sales       int  NOT NULL,
    coefficients  jsonb NOT NULL,
    UNIQUE (asset_class, fitted_on)
);
CREATE TABLE IF NOT EXISTS index_values (
    fit_id     bigint NOT NULL REFERENCES index_fits ON DELETE CASCADE,
    month      date   NOT NULL,
    log_index  double precision NOT NULL,
    PRIMARY KEY (fit_id, month)
);

CREATE TABLE IF NOT EXISTS rankers (
    ranker_id  bigserial PRIMARY KEY,
    fitted_on  date NOT NULL,
    n_labels   int  NOT NULL,
    weights    jsonb NOT NULL,
    note       text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS models (
    model_id         bigserial PRIMARY KEY,
    name             text NOT NULL UNIQUE,
    trained_through  date NOT NULL,
    feature_set      text NOT NULL,
    n_train          int  NOT NULL,
    params           jsonb NOT NULL,
    artifact         text NOT NULL,
    status           text NOT NULL CHECK (status IN ('champion','challenger','retired','rejected','frozen')),
    promoted_on      date,
    created_at       timestamptz NOT NULL DEFAULT now()
);

-- Blend weights and conformal quantiles, refreshed each month from out-of-sample scores.
CREATE TABLE IF NOT EXISTS calibrations (
    calibration_id  bigserial PRIMARY KEY,
    as_of           date NOT NULL,
    asset_class     text NOT NULL,
    role            text NOT NULL DEFAULT 'live',
    w_model         double precision NOT NULL,
    q_low           double precision NOT NULL,
    q_high          double precision NOT NULL,
    n_scores        int NOT NULL,
    UNIQUE (as_of, asset_class, role)
);

-- Out-of-sample scores: each month's new sales valued before any model trained on them.
CREATE TABLE IF NOT EXISTS monthly_scores (
    month        date   NOT NULL,
    role         text   NOT NULL CHECK (role IN ('champion','challenger','frozen','backtest')),
    model_id     bigint NOT NULL REFERENCES models,
    sale_id      bigint NOT NULL REFERENCES sales,
    asset_class  text   NOT NULL,
    actual       double precision NOT NULL,
    model_value  double precision NOT NULL,
    comp_value   double precision,
    value        double precision NOT NULL,
    low          double precision NOT NULL,
    high         double precision NOT NULL,
    n_good_comps int    NOT NULL,
    spread       double precision NOT NULL,
    PRIMARY KEY (month, role, sale_id)
);

CREATE TABLE IF NOT EXISTS retrain_runs (
    month             date PRIMARY KEY,
    champion_id       bigint REFERENCES models,
    challenger_id     bigint REFERENCES models,
    champion_mdape    double precision,
    challenger_mdape  double precision,
    n_sales           int NOT NULL,
    decision          text NOT NULL,
    reason            text NOT NULL,
    new_challenger_id bigint REFERENCES models
);

CREATE TABLE IF NOT EXISTS valuations (
    valuation_id   bigserial PRIMARY KEY,
    parcel_id      text NOT NULL REFERENCES parcels,
    as_of          date NOT NULL,
    channel        text NOT NULL CHECK (channel IN ('workbench','website','api')),
    model_id       bigint NOT NULL REFERENCES models,
    ranker_id      bigint NOT NULL REFERENCES rankers,
    index_fit_id   bigint NOT NULL REFERENCES index_fits,
    calibration_id bigint REFERENCES calibrations,
    model_value    double precision NOT NULL,
    comp_value     double precision,
    w_model        double precision NOT NULL,
    value          double precision NOT NULL,
    low            double precision NOT NULL,
    high           double precision NOT NULL,
    n_good_comps   int NOT NULL,
    spread         double precision NOT NULL,
    published      boolean NOT NULL,
    reason         text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS valuation_comps (
    valuation_id  bigint NOT NULL REFERENCES valuations ON DELETE CASCADE,
    sale_id       bigint NOT NULL REFERENCES sales,
    rank          int NOT NULL,
    score         double precision NOT NULL,
    adjusted_psf  double precision NOT NULL,
    dist_m        double precision NOT NULL,
    exploration   boolean NOT NULL,
    used          boolean NOT NULL,
    features      jsonb NOT NULL,
    PRIMARY KEY (valuation_id, sale_id)
);

CREATE TABLE IF NOT EXISTS comp_feedback (
    valuation_id  bigint NOT NULL,
    sale_id       bigint NOT NULL,
    kept          boolean NOT NULL,
    broker        text NOT NULL,
    created_on    date NOT NULL,
    PRIMARY KEY (valuation_id, sale_id),
    FOREIGN KEY (valuation_id, sale_id) REFERENCES valuation_comps (valuation_id, sale_id) ON DELETE CASCADE
);

-- Website requests. request_id is generated by the widget and doubles as the idempotency key.
CREATE TABLE IF NOT EXISTS web_requests (
    request_id     text PRIMARY KEY,
    received_on    date NOT NULL,
    contact_name   text NOT NULL,
    email          text NOT NULL,
    phone          text NOT NULL DEFAULT '',
    company        text NOT NULL DEFAULT '',
    address        text NOT NULL,
    parcel_id      text REFERENCES parcels,
    valuation_id   bigint REFERENCES valuations,
    outcome        text NOT NULL,
    crm_status     text NOT NULL DEFAULT 'pending' CHECK (crm_status IN ('pending','synced','failed')),
    crm_attempts   int  NOT NULL DEFAULT 0,
    crm_error      text NOT NULL DEFAULT '',
    person_id      bigint,
    org_id         bigint,
    deal_id        bigint UNIQUE
);

CREATE TABLE IF NOT EXISTS crm_events (
    event_id     text PRIMARY KEY,
    received_on  date NOT NULL,
    deal_id      bigint NOT NULL,
    action       text NOT NULL,
    status       text,
    payload      jsonb NOT NULL,
    outcome      text NOT NULL
);

CREATE TABLE IF NOT EXISTS sale_candidates (
    candidate_id  bigserial PRIMARY KEY,
    deal_id       bigint NOT NULL UNIQUE,
    parcel_id     text NOT NULL REFERENCES parcels,
    sale_date     date NOT NULL,
    price         numeric(14,0) NOT NULL,
    status        text NOT NULL CHECK (status IN ('pending','confirmed','duplicate','rejected')),
    reviewed_by   text,
    reviewed_on   date,
    sale_id       bigint REFERENCES sales
);

-- Feature ablations from the walk-forward backtest over the year before launch.
CREATE TABLE IF NOT EXISTS ablations (
    variant               text PRIMARY KEY,
    n_sales               int NOT NULL,
    mdape                 double precision NOT NULL,
    n_unused_density      int NOT NULL,
    mdape_unused_density  double precision NOT NULL,
    bias_unused_density   double precision NOT NULL,
    window_start          date NOT NULL,
    window_end            date NOT NULL
);
