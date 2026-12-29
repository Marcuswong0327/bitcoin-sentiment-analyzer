"""Streamlit entry point for the Bitcoin sentiment demonstration app."""

from __future__ import annotations

import streamlit as st

from src.theme import apply_theme
from src.views import analyse, batch, dashboard, home, how_it_works

st.set_page_config(
    page_title="Bitcoin sentiment",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

pages = [
    st.Page(home.render, title="Home / About", url_path="home", default=True),
    st.Page(analyse.render, title="Analyse a Tweet", url_path="analyse"),
    st.Page(batch.render, title="Batch Analysis", url_path="batch"),
    st.Page(dashboard.render, title="Model Results Dashboard", url_path="dashboard"),
    st.Page(how_it_works.render, title="How it works", url_path="how-it-works"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("**Bitcoin sentiment**")
    st.caption("Universiti Malaya")
    st.caption("WIH3001")
    st.caption("Wong Shi Quan")
    st.caption("24004617")

navigation.run()
