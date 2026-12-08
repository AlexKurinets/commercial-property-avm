"""Shared helpers for the brokers' dashboard: database reads, API calls, chart styling."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avm import db  # noqa: E402

API = os.environ.get("AVM_API_URL", "http://localhost:8301")
KEY = os.environ.get("AVM_BROKER_API_KEY", "dev-broker-key")

# reference categorical slots: 1 blue, 2 orange, 3 aqua; text stays in text inks
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9aa3ad", "#191919", "#666666"


@st.cache_resource
def _conn():
    return db.connect()


def q(sql: str, params=()) -> pd.DataFrame:
    conn = _conn()
    try:
        return pd.DataFrame(conn.execute(sql, params).fetchall())
    except Exception:
        st.cache_resource.clear()
        return pd.DataFrame(db.connect().execute(sql, params).fetchall())


def api(method: str, path: str, **kw):
    r = httpx.request(method, API + path, headers={"X-Api-Key": KEY}, timeout=30.0, **kw)
    r.raise_for_status()
    return r.json()


def money(v: float | None) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"${v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"${v:,.0f}"


def md_money(v) -> str:
    """For markdown text, where two dollar signs would start a formula."""
    return money(v).replace("$", "\\$")


def pct(v: float | None, digits: int = 1) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v * 100:.{digits}f}%"


def style(fig: go.Figure, height: int = 330, y_title: str = "", y_pct: bool = False) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color=INK, size=13), legend=dict(orientation="h", y=1.12, x=0),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor="#d0d4d9")
    fig.update_yaxes(gridcolor="#eceff2", zeroline=False, title=y_title, tickformat=".0%" if y_pct else None)
    return fig


def page_header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)
