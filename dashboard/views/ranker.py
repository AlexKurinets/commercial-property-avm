import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import AQUA, BLUE, page_header, pct, q, style

page_header("Comparable ranker",
            "Brokers mark each suggested comparable keep or drop. Once 200 new labels exist, a logistic regression is "
            "refit on all of them and replaces the ranker that orders the list.")

fb = q("SELECT date_trunc('month', f.created_on)::date AS month, f.kept, vc.rank, vc.exploration "
       "FROM comp_feedback f JOIN valuation_comps vc USING (valuation_id, sale_id)")
if fb.empty:
    st.info("No broker feedback yet.")
    st.stop()
top = fb[(~fb["exploration"]) & (fb["rank"] <= 5)]
exp = fb[fb["exploration"]]
by = top.groupby("month")["kept"].mean()
by_exp = exp.groupby("month")["kept"].mean()
months = sorted(by.index)
refits = q("SELECT fitted_on, n_labels, weights, note FROM rankers ORDER BY fitted_on, ranker_id")

k = st.columns(4)
k[0].metric("Top-five comps kept, first 3 months", pct(top[top["month"].isin(months[:3])]["kept"].mean(), 0))
k[1].metric("Top-five comps kept, last 3 months", pct(top[top["month"].isin(months[-3:])]["kept"].mean(), 0))
k[2].metric("Keep or drop labels", f"{len(fb):,}")
k[3].metric("Ranker refits", f"{max(len(refits) - 1, 0)}")

st.subheader("Share of top-five comparables brokers kept, by month")
fig = go.Figure()
fig.add_trace(go.Scatter(x=by.index, y=by.values, name="Top five", mode="lines+markers",
                         line=dict(color=BLUE, width=2), marker=dict(size=8), hovertemplate="%{y:.0%}"))
fig.add_trace(go.Scatter(x=by_exp.index, y=by_exp.values, name="Lower-ranked checks", mode="lines+markers",
                         line=dict(color=AQUA, width=2), marker=dict(size=8), hovertemplate="%{y:.0%}"))
st.plotly_chart(style(fig, y_pct=True).update_yaxes(range=[0, 1]), width="stretch", config={"displayModeBar": False})
st.caption("A falling line for the lower-ranked checks means the ranker has stopped burying sales brokers want.")

st.subheader("Weights: hand-set start against the latest fit")
if len(refits):
    first, last = refits.iloc[0]["weights"], refits.iloc[-1]["weights"]
    labels = {"intercept": "Intercept", "dist_km": "Distance (per km)", "months_since": "Months since sale",
              "abs_log_size": "Size difference (log)", "age_diff": "Age difference (per decade)",
              "far_diff": "Allowed density difference", "same_submarket": "Same submarket",
              "used_diff": "Difference in density already used"}
    w = pd.DataFrame({"Feature": [labels[f] for f in labels], "Hand-set": [first[f] for f in labels],
                      "Latest fit": [last[f] for f in labels]})
    st.dataframe(w, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Hand-set", "Latest fit"]})
    hist = refits.assign(fitted_on=pd.to_datetime(refits["fitted_on"]).dt.strftime("%Y-%m-%d"))
    st.dataframe(hist[["fitted_on", "n_labels", "note"]].rename(
        columns={"fitted_on": "Fitted on", "n_labels": "Labels", "note": "Note"}), hide_index=True, width="stretch")
