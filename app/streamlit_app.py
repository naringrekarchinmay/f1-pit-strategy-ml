"""F1 Pit Strategy ML: multi-track Streamlit dashboard (entry point).

Run with::

    streamlit run app/streamlit_app.py

This file draws the shared night track and navigation, then runs one page from
``app/views/``. Not ``pages/``: Streamlit would add its own navigation for it.
"""
import streamlit as st

from _night import shell

st.set_page_config(page_title="F1 Pit Strategy ML", page_icon="🏎️", layout="wide", initial_sidebar_state="collapsed")

pages = {
    "Home": st.Page("views/0_Home.py", title="Home", default=True),
    "Overview": st.Page("views/1_Project_Overview.py", title="Project Overview"),
    "Tracks": st.Page("views/2_Track_Explorer.py", title="Track Explorer"),
    "Compare": st.Page("views/3_Strategy_Comparison.py", title="Strategy Comparison"),
    "Predictions": st.Page("views/4_Model_Predictions.py", title="Model Predictions"),
    "Explainability": st.Page("views/5_Explainability.py", title="Explainability"),
}
current = st.navigation(list(pages.values()), position="hidden")
shell(pages, current)
current.run()
