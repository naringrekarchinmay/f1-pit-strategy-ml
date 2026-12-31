"""Page 3: Strategy Comparison — compare two races side by side."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from html import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from _night import RED, YELLOW, chart, deck, hero
from _shared import load_laps

hero("Two races, side by side", "How stops, stint lengths and tyre choices differ from one track to another.")

laps = load_laps()
if laps.empty:
    st.info("Combined laps dataset not found. Run the Phase 4 builder first.")
    st.stop()


def _summary(df):
    pit = df[df["pit_in_time"].notna()] if "pit_in_time" in df else df[df.get("is_pit_lap", False)]
    stops_per_driver = pit.groupby("driver").size().mean() if not pit.empty else 0.0
    stint_len = df.groupby(["driver", "stint"]).size().mean() if "stint" in df else float("nan")
    sc_share = pit["safety_car_or_vsc_flag"].astype(bool).mean() if not pit.empty and "safety_car_or_vsc_flag" in pit else 0.0
    return {
        "avg_pit_stops": round(float(stops_per_driver), 2),
        "avg_stint_length": round(float(stint_len), 2),
        "pit_under_sc_vsc_share": round(float(sc_share), 2),
    }


with deck():
    races = sorted(laps["race_name"].dropna().unique())
    c1, c2 = st.columns(2)
    race_a = c1.selectbox("Race A", races, index=0)
    race_b = c2.selectbox("Race B", races, index=min(1, len(races) - 1))

    COLORS = {race_b: YELLOW, race_a: RED}
    da = laps[laps["race_name"] == race_a]
    db = laps[laps["race_name"] == race_b]
    sa, sb = _summary(da), _summary(db)

    st.subheader("Key strategy metrics")
    rows = ""
    for label, key in [
        ("Stops per driver who stopped", "avg_pit_stops"),
        ("Laps per stint", "avg_stint_length"),
        ("Share of stops under safety car", "pit_under_sc_vsc_share"),
    ]:
        top = max(sa[key], sb[key]) or 1
        rows += f"<span>{label}</span>"
        for race, value, color in [(race_a, sa[key], RED), (race_b, sb[key], YELLOW)]:
            shown = f"{value:.0%}" if key.endswith("share") else f"{value:.2f}"
            rows += (f'<div><i><s style="width:{value / top:.1%};background:{color}"></s></i>'
                     f"<em><b>{shown}</b> {escape(race)}</em></div>")
    st.html(f'<div class="versus">{rows}</div>')

    st.subheader("When drivers stopped")
    both = pd.concat([da.assign(race=race_a), db.assign(race=race_b)] if race_a != race_b else [da.assign(race=race_a)])
    pits = both[both["pit_in_time"].notna()] if "pit_in_time" in both else both.iloc[0:0]
    if pits.empty:
        st.write("No pit stops recorded for these races.")
    else:
        chart(px.histogram(
            pits, x="lap_number", color="race", facet_row="race", nbins=40, color_discrete_map=COLORS,
            labels={"lap_number": "Pit-in lap"},
        ).for_each_annotation(lambda a: a.update(text="")).update_yaxes(title_text="Stops").update_layout(height=420))

    st.subheader("Compound usage")
    comp = []
    for label, df in [(race_a, da), (race_b, db)]:
        if "compound" in df:
            u = df["compound"].value_counts(normalize=True).reset_index()
            u.columns = ["compound", "share"]
            u["race"] = label
            comp.append(u)
    if comp:
        comp_df = pd.concat(comp, ignore_index=True)
        chart(px.bar(
            comp_df, x="compound", y="share", color="race", barmode="group", color_discrete_map=COLORS,
            labels={"compound": "", "share": "Share of laps"},
        ).update_yaxes(tickformat=".0%"))
