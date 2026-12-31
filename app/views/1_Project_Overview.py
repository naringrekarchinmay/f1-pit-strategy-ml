"""Page 1: Project Overview."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from _night import deck, facts, hero
from _shared import load_laps, load_metadata, load_model_ready

hero(
    "Project overview",
    "The goal: study pit strategy across the 2025 season, and build an exploratory model that flags "
    "when a driver is more likely than usual to pit soon.",
)

laps = load_laps()
model_ready = load_model_ready()
meta = load_metadata()

with deck():
    st.subheader("Dataset")
    if laps.empty:
        st.info("Combined laps dataset not found. Run the Phase 4 builder first.")
    else:
        facts({
            "Races": laps["race_name"].nunique(),
            "Lap records": f"{len(laps):,}",
            "Drivers": laps["driver"].nunique(),
            "Teams": laps["team"].nunique() if "team" in laps else 0,
        })

    st.subheader("Target variable")
    st.markdown(
        "`will_pit_next_3_laps` is **1** if the driver makes a pit stop within the next 3 laps, "
        "and **0** otherwise. Features come from current and past laps, except that the next lap helps "
        "decide whether a pit lane visit was a stop, and race distance is taken from the laps run."
    )
    if not model_ready.empty and "will_pit_next_3_laps" in model_ready:
        bal = model_ready["will_pit_next_3_laps"].value_counts(normalize=True)
        st.write(
            f"Class balance — positives: **{bal.get(1, 0):.1%}**, negatives: **{bal.get(0, 0):.1%}** "
            f"({int(model_ready['will_pit_next_3_laps'].sum()):,} positive rows of {len(model_ready):,})."
        )
    else:
        st.info("Model-ready dataset not found. Run `python src/features/build_features.py`.")

    st.subheader("Model summary")
    if meta:
        facts({
            "Best model": meta.get("best_model", "n/a").replace("_", " ").capitalize(),
            "Train races": meta.get("n_train_races", "n/a"),
            "Test races": meta.get("n_test_races", "n/a"),
        })
        seasons = ", ".join(str(year) for year in meta.get("seasons", []))
        st.caption(f"Seasons: {seasons or 'n/a'}. Validation: {meta.get('validation', 'n/a')}.")
    else:
        st.info("No trained model metadata found. Run `python src/models/train_global_model.py`.")

    st.subheader("Current limitations")
    st.markdown(
        """
        - Predictions are **educational/exploratory**, not professional strategy software.
        - The pit target is imbalanced; recall/precision are modest and reported honestly.
        - The model learned from 2023 to 2025, but this app shows the 2025 races only.
        - Monaco is the weak spot: always guessing the average rate beats the model there in every season tested.
        - Weather was joined and tested on 2025, but did not clearly improve the model, so it is **not used**.
        - Pit detection relies on FastF1 and OpenF1 timing, which occasionally misses laps.
        """
    )
