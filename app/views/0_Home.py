"""Home: what the project asks, and the season at a glance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go
import streamlit as st

from _night import BLUE, YELLOW, chart, deck, facts, hero
from _shared import dataset_status, load_laps

REPLAY = "views/4_Model_Predictions.py"
laps = load_laps()

hero(
    "Who pits in the next three laps?",
    "A model gave every lap of the 2025 season a pit chance. Replay a race and compare it with the real stops.",
    tall=True,
)
with st.container(key="stage"):
    if st.button("Replay a race", key="go"):
        st.switch_page(REPLAY)

with deck():
    if laps.empty:
        st.warning(
            "Combined laps dataset not found. Run the builder:\n\n"
            "`python src/data/build_all_tracks_dataset.py --year 2025 --session R`"
        )
    else:
        facts({
            "Races": laps["race_name"].nunique(),
            "Lap records": f"{len(laps):,}",
            "Drivers": laps["driver"].nunique(),
            "Pit stops": int(laps["pit_in_time"].notna().sum()),
        })
        st.subheader("Pit stops per race")
        st.caption("Pick a bar to replay that race.")
        season = (
            laps.assign(stop=laps["pit_in_time"].notna())
            .groupby(["year", "round_number", "race_name"], as_index=False)["stop"].sum()
        )
        fig = go.Figure(go.Bar(
            x=season["race_name"], y=season["stop"], text=season["stop"], textposition="outside", cliponaxis=False,
            marker_color=BLUE, selected_marker_color=YELLOW, hovertemplate="%{x}: %{y} stops<extra></extra>",
        ))
        fig.update_layout(height=340, bargap=0.18, dragmode=False, margin=dict(t=24, r=0, b=110, l=0))
        fig.update_xaxes(tickangle=90, showgrid=False, fixedrange=True)
        fig.update_yaxes(visible=False, fixedrange=True)
        picked = chart(fig, key="season", on_select="rerun", selection_mode="points")
        if picked and picked["selection"]["points"]:
            st.session_state["race"] = picked["selection"]["points"][0]["x"]
            st.switch_page(REPLAY)
    st.caption(
        "Race data for 2025 comes from [FastF1](https://docs.fastf1.dev/). The model also learned from 2023 and 2024 "
        "data by [OpenF1](https://openf1.org/), used under "
        "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and converted to this project's format. "
        "Predictions are exploratory and educational, not professional race strategy software."
    )
    with st.expander("Artifact status"):
        for name, found in dataset_status().items():
            st.write(f"`{name}`: {'found' if found else 'missing'}")
