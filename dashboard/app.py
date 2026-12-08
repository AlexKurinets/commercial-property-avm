"""Brokers' dashboard: valuation workbench, accuracy, comparable ranker, website and Pipedrive."""
import streamlit as st

st.set_page_config(page_title="Commercial property AVM", layout="wide")

pages = [
    st.Page("views/workbench.py", title="Valuation workbench", url_path="workbench", default=True),
    st.Page("views/accuracy.py", title="Accuracy and retraining", url_path="accuracy"),
    st.Page("views/ranker.py", title="Comparable ranker", url_path="ranker"),
    st.Page("views/crm.py", title="Website and Pipedrive", url_path="crm"),
]
st.navigation(pages).run()
