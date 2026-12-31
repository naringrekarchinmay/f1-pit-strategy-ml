"""F1 Pit Strategy ML: multi-track Streamlit dashboard (entry point).

Run with::

    streamlit run app/streamlit_app.py

This file draws the shared night track and navigation, then runs one page from
``app/pages/``.
"""
import streamlit as st

from _night import shell

st.set_page_config(page_title="F1 Pit Strategy ML", page_icon="🏎️", layout="wide", initial_sidebar_state="collapsed")

pages = {
    "Home": st.Page("pages/0_Home.py", title="Home", default=True),
    "Overview": st.Page("pages/1_Project_Overview.py", title="Project Overview"),
    "Tracks": st.Page("pages/2_Track_Explorer.py", title="Track Explorer"),
    "Compare": st.Page("pages/3_Strategy_Comparison.py", title="Strategy Comparison"),
    "Predictions": st.Page("pages/4_Model_Predictions.py", title="Model Predictions"),
    "Explainability": st.Page("pages/5_Explainability.py", title="Explainability"),
}
current = st.navigation(list(pages.values()), position="hidden")
shell(pages, current)
current.run()
