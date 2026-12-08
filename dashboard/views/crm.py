import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BLUE, ORANGE, page_header, pct, q, style

page_header("Website and Pipedrive",
            "Website requests get a range on the page only when the comparables support one; every request becomes a "
            "Pipedrive deal either way. Won deals come back by webhook and join the training data once a broker "
            "confirms the price.")

w = q("SELECT request_id, received_on, contact_name, email, address, outcome, crm_status, deal_id FROM web_requests")
if w.empty:
    st.info("No website requests yet.")
    st.stop()
w["month"] = pd.to_datetime(w["received_on"]).dt.to_period("M").dt.to_timestamp()
w["shown"] = w["outcome"] == "range"
c = q("SELECT c.deal_id, c.sale_date, c.price::float AS price, c.status, c.reviewed_by, c.reviewed_on, p.address, "
      "s.sale_id, (SELECT count(*) FROM sales d WHERE d.duplicate_of = s.sale_id) AS deed_matches "
      "FROM sale_candidates c JOIN parcels p USING (parcel_id) LEFT JOIN sales s ON s.sale_id = c.sale_id "
      "ORDER BY c.sale_date DESC")

k = st.columns(4)
k[0].metric("Website requests since launch", f"{len(w):,}")
k[1].metric("Range shown on the page", pct(w["shown"].mean(), 0))
k[2].metric("Pipedrive deals created", f"{(w['crm_status'] == 'synced').sum():,}")
k[3].metric("Won deals added to training", f"{(c['status'] == 'confirmed').sum() if len(c) else 0:,}")

st.subheader("Requests per month")
g = w.groupby(["month", "shown"]).size().unstack(fill_value=0).rename(columns={True: "Range shown", False: "Broker follows up"})
fig = go.Figure()
for name, color in [("Range shown", BLUE), ("Broker follows up", ORANGE)]:
    if name in g:
        fig.add_trace(go.Bar(x=g.index, y=g[name], name=name, marker=dict(color=color, line=dict(color="white", width=2)),
                             hovertemplate="%{y}"))
fig.update_layout(barmode="stack", bargap=0.35)
st.plotly_chart(style(fig, height=300, y_title="requests"), width="stretch", config={"displayModeBar": False})

reasons = w[~w["shown"]]["outcome"].str.replace("broker: ", "", regex=False).value_counts()
st.caption("Why a request went to a broker: " + "; ".join(f"{r} ({n})" for r, n in reasons.items()) + ".")

st.subheader("Latest requests")
latest = w.sort_values(["received_on", "request_id"], ascending=False).head(15).copy()
short = {"range": "range shown", "broker: range wider than plus or minus 25%": "broker: range too wide",
         "broker: fewer than 3 good comparables": "broker: under 3 good comps"}
latest["outcome"] = latest["outcome"].map(lambda o: short.get(o, o))
st.dataframe(latest[["received_on", "contact_name", "email", "address", "outcome", "deal_id", "crm_status"]]
             .rename(columns={"received_on": "Received", "contact_name": "Contact", "email": "Email",
                              "address": "Property", "outcome": "Outcome", "deal_id": "Deal",
                              "crm_status": "Sync"}), hide_index=True, width="stretch")

st.subheader("Won deals coming back from Pipedrive")
if len(c):
    dup = int((c["status"] == "duplicate").sum())
    if dup:
        st.caption(f"{dup} won deals described a sale already in the data (the owner had asked twice, or the deed "
                   f"had already arrived), so they were linked to it instead of added again.")
    c["County deed later matched"] = c["deed_matches"].map(lambda n: "yes" if n else "not yet")
    st.dataframe(c[["deal_id", "address", "sale_date", "price", "status", "reviewed_by", "County deed later matched"]]
                 .rename(columns={"deal_id": "Deal", "address": "Property", "sale_date": "Sold", "price": "Price",
                                  "status": "Status", "reviewed_by": "Confirmed by"}),
                 hide_index=True, width="stretch", height=280,
                 column_config={"Price": st.column_config.NumberColumn(format="$%,.0f")})

st.subheader("County feeds: batches held back and records excluded")
qb = q("SELECT batch_id, rows, reason FROM ingest_batches WHERE status = 'quarantined' ORDER BY month")
for r in qb.itertuples():
    resent = q("SELECT status FROM ingest_batches WHERE batch_id = %s", (r.batch_id + "-resent",))
    st.warning(f"Batch {r.batch_id} ({r.rows} records) held back: {r.reason.replace('$', chr(92) + '$')}."
               + (" The feed re-sent it the next month and it loaded." if len(resent) else ""))
ex = q("SELECT exclusion_reason AS reason, count(*) AS n FROM sales WHERE NOT arms_length GROUP BY 1 ORDER BY 2 DESC")
tot = q("SELECT count(*) AS n FROM sales")["n"].iloc[0]
ex["Share of all records"] = ex["n"] / tot * 100
st.dataframe(ex.rename(columns={"reason": "Excluded because", "n": "Records"}), hide_index=True, width="stretch",
             column_config={"Share of all records": st.column_config.NumberColumn(format="%.1f%%")})
