import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import AQUA, BLUE, INK, ORANGE, api, md_money, money, page_header, q, style

page_header("Valuation workbench",
            "Value any property with the live model, check the comparables behind the number, and mark each one "
            "keep or drop. Those clicks are what the comparable ranker learns from.")

params = st.query_params
default_q = params.get("q", os.environ.get("AVM_DEMO_QUERY", "Foundry"))
c1, c2 = st.columns([2, 3])
query = c1.text_input("Search an address", value=default_q)
items = api("GET", "/v1/parcels", params={"q": query, "limit": 50})["items"] if query.strip() else []
pre = params.get("parcel")
if pre and pre not in [i["parcel_id"] for i in items]:
    linked = q("SELECT parcel_id, address, asset_class, building_sf FROM parcels WHERE parcel_id = %s", (pre,))
    items = linked.to_dict("records") + items
if not items:
    st.info("No address matches. Try a street name such as Foundry, Harbor or Quarry.")
    st.stop()
labels = {f"{i['address']}  ({i['asset_class']}, {i['building_sf']:,} sf)": i["parcel_id"] for i in items}
ids = list(labels.values())
choice = c2.selectbox("Property", list(labels), index=ids.index(pre) if pre in ids else 0)
pid = labels[choice]

health = api("GET", "/health")
latest = q("SELECT max(v.valuation_id) AS vid FROM valuations v JOIN models m USING (model_id) "
           "WHERE v.parcel_id = %s AND v.channel = 'workbench' AND m.name = %s AND v.as_of = %s",
           (pid, health["live_model"], health["today"]))
vid = latest["vid"].iloc[0] if len(latest) and pd.notna(latest["vid"].iloc[0]) else None
if vid is None:
    v = api("POST", "/v1/valuations", json={"parcel_id": pid})
else:
    v = api("GET", f"/v1/valuations/{int(vid)}")

m = st.columns(5)
m[0].metric("Estimate", money(v["value"]))
m[1].metric("80% range, low", money(v["low"]))
m[2].metric("80% range, high", money(v["high"]))
m[3].metric("Weight on model", f"{v['w_model']:.0%}")
m[4].metric("Good comparables", v["n_good_comps"])
if v["published"]:
    st.success(f"Website: this range would be shown to the owner ({v['reason']}).")
else:
    st.warning(f"Website: a broker calls instead of showing a number ({v['reason']}).")
st.caption(f"Valued as of {v['as_of']} with model {v['model_name']}. Model alone: {md_money(v['model_value'])}; "
           f"comparables alone: {md_money(v['comp_value'])}. "
           f"{v['asset_class'].title()}, {v['building_sf']:,} sf on a {v['lot_sf']:,} sf lot, built {v['year_built']}, "
           f"zoned {v['zoning_code']} (allowed density {v['zoning_far']:.1f}).")

comps = pd.DataFrame(v["comps"])
if comps.empty:
    st.warning("No arm's-length sales of this asset class within 6 km in the last three years.")
    st.stop()

subj = q("SELECT ST_X(geom) AS x, ST_Y(geom) AS y FROM parcels WHERE parcel_id = %s", (pid,))
left, right = st.columns([3, 2])
with left:
    st.subheader("Where the comparables are")
    fig = go.Figure()
    groups = [("Used in the estimate", comps["used"] & ~comps["exploration"], BLUE),
              ("Shown, not used", ~comps["used"] & ~comps["exploration"], ORANGE),
              ("Lower-ranked check", comps["exploration"], AQUA)]
    for name, mask, color in groups:
        g = comps[mask]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(
            x=g["x"] / 1000, y=g["y"] / 1000, mode="markers", name=name,
            marker=dict(size=11, color=color, line=dict(color="white", width=2)),
            customdata=g[["address", "rank", "score", "adjusted_psf"]],
            hovertemplate="%{customdata[0]}<br>rank %{customdata[1]}, score %{customdata[2]:.2f}<br>"
                          "adjusted $%{customdata[3]:,.0f}/sf<extra></extra>"))
    fig.add_trace(go.Scatter(x=subj["x"] / 1000, y=subj["y"] / 1000, mode="markers", name="This property",
                             marker=dict(size=16, symbol="star", color=INK, line=dict(color="white", width=2)),
                             hovertemplate=v["address"] + "<extra></extra>"))
    style(fig, height=360)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="km east", showgrid=True, gridcolor="#eceff2")
    fig.update_yaxes(title="km north", scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
with right:
    st.subheader("How the number is built")
    st.markdown(
        f"- Comparables: score-weighted median of the adjusted price per sq ft of the top five, "
        f"times {v['building_sf']:,} sf = **{md_money(v['comp_value'])}**\n"
        f"- Model: LightGBM on index-adjusted price per sq ft = **{md_money(v['model_value'])}**\n"
        f"- Blend in log space, {v['w_model']:.0%} model = **{md_money(v['value'])}**\n"
        f"- 80% range scales with how much the comparables disagree: "
        f"**{md_money(v['low'])} to {md_money(v['high'])}**")

st.subheader("Comparables")
st.caption("Ranked by the odds a broker keeps them. The two rows marked as lower-ranked checks are drawn from "
           "further down the list so the ranker can learn what it buried. Tick Keep or clear it, then save.")
show = comps.assign(
    Keep=comps["kept"].fillna(comps["used"]).astype(bool),
    Sold=pd.to_datetime(comps["sale_date"]).dt.strftime("%b %Y"),
).rename(columns={"rank": "Rank", "address": "Address", "price": "Price", "price_psf": "$/sf",
                  "adjusted_psf": "Adjusted $/sf", "score": "Score", "used": "Used",
                  "exploration": "Lower-ranked check"})
show["km"] = comps["dist_m"] / 1000
cols = ["Keep", "Rank", "Address", "Sold", "Price", "$/sf", "Adjusted $/sf", "km", "Score", "Used", "Lower-ranked check"]
edited = st.data_editor(
    show[cols], hide_index=True, width="stretch", disabled=cols[1:],
    column_config={"Price": st.column_config.NumberColumn(format="$%,.0f"),
                   "$/sf": st.column_config.NumberColumn(format="$%,.0f"),
                   "Adjusted $/sf": st.column_config.NumberColumn(format="$%,.0f"),
                   "km": st.column_config.NumberColumn(format="%.1f"),
                   "Score": st.column_config.NumberColumn(format="%.2f")})
b1, b2 = st.columns([1, 4])
broker = b2.text_input("Broker", value="broker-demo", label_visibility="collapsed")
if b1.button("Save keep / drop", type="primary"):
    items = [{"sale_id": int(s), "kept": bool(k)} for s, k in zip(comps["sale_id"], edited["Keep"])]
    r = api("POST", f"/v1/valuations/{v['valuation_id']}/feedback", json={"broker": broker, "items": items})
    st.success(f"Saved {r['saved']} labels for the next ranker refit.")
