import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, GREY, ORANGE, page_header, pct, q, style

page_header("Accuracy and retraining",
            "Every month the live system values that month's new sales before anything trains on them. The frozen "
            "launch model gets the same data feeds but no refits of its model, index, ranker or calibration, and "
            "scores the same sales.")

s = q("SELECT month, role, asset_class, actual, value, low, high FROM monthly_scores "
      "WHERE role IN ('champion', 'frozen')")
if s.empty:
    st.info("No scores yet. Run the seed.")
    st.stop()
s["err"] = s["value"] / s["actual"] - 1
s["ape"] = s["err"].abs()
s["in10"] = s["ape"] <= 0.10
s["covered"] = (s["actual"] >= s["low"]) & (s["actual"] <= s["high"])
months = sorted(s["month"].unique())
last6 = months[-6:]
live = s[s["role"] == "champion"]
frozen = s[s["role"] == "frozen"]
l6, f6 = live[live["month"].isin(last6)], frozen[frozen["month"].isin(last6)]
first6 = live[live["month"].isin(months[:6])]

st.caption(f"Headline figures cover the last six months, {pd.Timestamp(last6[0]):%b %Y} to {pd.Timestamp(last6[-1]):%b %Y}.")
k = st.columns(5)
k[0].metric("Live model error", pct(l6["ape"].median()),
            delta=f"{(l6['ape'].median() - f6['ape'].median()) * 100:+.1f} pts vs frozen", delta_color="inverse")
k[1].metric("Frozen model error", pct(f6["ape"].median()))
k[2].metric("Live within 10%", pct(l6["in10"].mean(), 0))
k[3].metric("Live inside 80% range", pct(l6["covered"].mean(), 0))
k[4].metric("Frozen inside 80% range", pct(f6["covered"].mean(), 0))


def rolling(df: pd.DataFrame, fn) -> pd.Series:
    out = {}
    for i, m in enumerate(months):
        w = df[df["month"].isin(months[max(0, i - 2):i + 1])]
        out[m] = fn(w)
    return pd.Series(out)


st.subheader("Median error on each month's new sales (3-month rolling)")
fig = go.Figure()
for name, df, color in [("Live model (retrained monthly)", live, BLUE), ("Frozen launch model", frozen, ORANGE)]:
    r = rolling(df, lambda w: w["ape"].median())
    fig.add_trace(go.Scatter(x=r.index, y=r.values, name=name, mode="lines+markers",
                             line=dict(color=color, width=2), marker=dict(size=8),
                             hovertemplate="%{y:.1%}"))
st.plotly_chart(style(fig, y_pct=True).update_yaxes(tickformat=".1%"), width="stretch", config={"displayModeBar": False})

st.subheader("Drift: median signed error by asset class (3-month rolling)")
cls = st.radio("Asset class", ["office", "industrial", "multifamily", "retail"], horizontal=True,
               label_visibility="collapsed")
fig = go.Figure()
for name, df, color in [("Live model", live, BLUE), ("Frozen launch model", frozen, ORANGE)]:
    r = rolling(df[df["asset_class"] == cls], lambda w: w["err"].median())
    fig.add_trace(go.Scatter(x=r.index, y=r.values, name=name, mode="lines+markers",
                             line=dict(color=color, width=2), marker=dict(size=8), hovertemplate="%{y:+.1%}"))
fig.add_hline(y=0, line=dict(color=GREY, width=1))
st.plotly_chart(style(fig, height=300, y_pct=True).update_yaxes(tickformat="+.0%"), width="stretch",
                config={"displayModeBar": False})
st.caption("Above zero means valuations ran high. Office values fell about 12% a year in 2025 and 2026, so a model "
           "that stops learning drifts high; in the gentler classes each new assessment roll carries part of the "
           "market move into the frozen model, which is why its median error stays close.")

st.subheader("Inside the 80% range (3-month rolling)")
r = rolling(live, lambda w: w["covered"].mean())
fig = go.Figure(go.Scatter(x=r.index, y=r.values, name="Live model", mode="lines+markers",
                           line=dict(color=BLUE, width=2), marker=dict(size=8), hovertemplate="%{y:.0%}"))
fig.add_hline(y=0.8, line=dict(color=GREY, width=1, dash="dash"), annotation_text="80% target",
              annotation_position="top left")
st.plotly_chart(style(fig, height=260, y_pct=True).update_yaxes(range=[0.5, 1.0]), width="stretch",
                config={"displayModeBar": False})
st.subheader("Last 6 months by asset class")
rows = []
for c in ["industrial", "multifamily", "retail", "office"]:
    a, b = l6[l6["asset_class"] == c], f6[f6["asset_class"] == c]
    rows.append({"Class": c, "Sales": len(a), "Live error": pct(a["ape"].median()),
                 "Frozen error": pct(b["ape"].median()), "Live bias": f"{a['err'].median() * 100:+.1f}%",
                 "Frozen bias": f"{b['err'].median() * 100:+.1f}%", "Live in range": pct(a["covered"].mean(), 0),
                 "Frozen in range": pct(b["covered"].mean(), 0)})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("Monthly retraining: shadow month, then promote or hold back")
runs = q("SELECT r.month, r.n_sales, c.name AS live, ch.name AS challenger, r.champion_mdape, r.challenger_mdape, "
         "r.decision, r.reason FROM retrain_runs r LEFT JOIN models c ON c.model_id = r.champion_id "
         "LEFT JOIN models ch ON ch.model_id = r.challenger_id ORDER BY r.month DESC")
runs["month"] = pd.to_datetime(runs["month"]).dt.strftime("%Y-%m")
runs["champion_mdape"] = runs["champion_mdape"] * 100
runs["challenger_mdape"] = runs["challenger_mdape"] * 100
st.dataframe(runs.rename(columns={"month": "Month", "n_sales": "New sales", "live": "Live model",
                                  "challenger": "Challenger in shadow", "champion_mdape": "Live error",
                                  "challenger_mdape": "Challenger error", "decision": "Decision", "reason": "Reason"}),
             hide_index=True, width="stretch", height=300,
             column_config={"Live error": st.column_config.NumberColumn(format="%.1f%%"),
                            "Challenger error": st.column_config.NumberColumn(format="%.1f%%")})

st.subheader("What went wrong first, reproduced on the year before launch")
ab = q("SELECT * FROM ablations ORDER BY variant")
if len(ab):
    names = {"full": "Production features, roll known on the sale date",
             "building_only": "Building area only (no lot size or allowed density)",
             "leaky_roll": "Roll published after the sale (leaks the price)"}
    ab["Variant"] = ab["variant"].map(names)
    for col in ["mdape", "mdape_unused_density", "bias_unused_density"]:
        ab[col] = ab[col] * 100
    st.dataframe(ab[["Variant", "n_sales", "mdape", "n_unused_density", "mdape_unused_density", "bias_unused_density"]]
                 .rename(columns={"n_sales": "Sales", "mdape": "Median error", "n_unused_density": "High unused density",
                                  "mdape_unused_density": "Median error there", "bias_unused_density": "Median bias there"}),
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%+.1f%%" if "bias" in c else "%.1f%%")
                                for c in ["Median error", "Median error there", "Median bias there"]})
    st.caption("High unused density: zoning allows at least five times the floor area standing on the lot. "
               "Model alone, walk-forward by quarter.")
