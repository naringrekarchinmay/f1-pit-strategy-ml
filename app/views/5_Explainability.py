"""Page 5: Explainability: feature importance, SHAP, and summary."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from _night import BLUE, YELLOW, chart, deck, hero
from _shared import FIGURES_DIR, REPORTS_DIR

hero("What drives the pit chance", "Which facts about a lap push the pit chance up or down.")

SHAP = FIGURES_DIR / "explainability" / "shap_summary.png"
REPORT = REPORTS_DIR / "model_explainability_summary.md"


def report_table(text: str, heading: str) -> pd.DataFrame:
    """Read the Markdown table under a heading that starts with ``heading``."""
    found = re.search(rf"## {re.escape(heading)}[^\n]*\n((?:\|[^\n]*\n)+)", text)
    if not found:
        return pd.DataFrame()
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in found.group(1).splitlines()]
    table = pd.DataFrame(rows[2:], columns=rows[0])
    return table.assign(importance=pd.to_numeric(table["importance"]))


with deck():
    text = REPORT.read_text() if REPORT.is_file() else ""
    if not text:
        st.info("No explainability report found. Run `python src/models/explain_model.py`.")
    for column, title, heading, color, note in zip(
        st.columns(2),
        ("Weight in the model", "Loss when shuffled"),
        ("Top features (native importance)", "Top features (permutation importance"),
        (BLUE, YELLOW),
        ("How much the model's decision trees rely on each feature. The shares add up to 1.", "How much worse the model gets when one feature is scrambled."),
    ):
        table = report_table(text, heading)
        if table.empty:
            continue
        with column:
            st.subheader(title)
            st.caption(note)
            fig = px.bar(table[::-1], x="importance", y="feature", labels={"importance": "", "feature": ""})
            chart(fig.update_traces(marker_color=color).update_layout(height=420, margin=dict(l=170, t=12)))
    if SHAP.is_file():
        st.subheader("SHAP summary")
        st.caption("Each dot is one lap. Dots to the right raised the pit chance; red dots had a high value for that feature.")
        st.image(str(SHAP))
    if "## Answers" in text:
        st.subheader("Answers to key questions")
        # The report ends with a list of figure paths, which is redundant here.
        st.markdown(text.split("## Answers to key questions")[1].split("## Figures")[0])
