"""Postgres helpers."""
from __future__ import annotations

from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from .config import settings

SCHEMA = Path(__file__).resolve().parents[2] / "db" / "schema.sql"
if not SCHEMA.exists():  # installed package inside the image
    SCHEMA = Path("/app/db/schema.sql")

TABLES = ["ablations", "sale_candidates", "crm_events", "web_requests", "comp_feedback", "valuation_comps", "valuations",
          "retrain_runs", "monthly_scores", "calibrations", "models", "rankers", "index_values", "index_fits",
          "sales", "ingest_batches", "deed_records", "assessments", "parcels", "stations", "submarkets"]


def connect(url: str | None = None, autocommit: bool = True) -> psycopg.Connection:
    return psycopg.connect(url or settings().database_url, row_factory=dict_row, autocommit=autocommit,
                           prepare_threshold=None)


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))


def reset(conn: psycopg.Connection) -> None:
    for t in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    apply_schema(conn)


def copy_rows(conn: psycopg.Connection, table: str, columns: list[str], rows) -> None:
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as cp:
            for r in rows:
                cp.write_row(r)
