"""The night-race look: track background, navigation, page openings and replay."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

NIGHT = Path(__file__).resolve().parent / "night"
RED, YELLOW, BLUE, INK, MUTED = "#FF3355", "#FFC906", "#6D8DFF", "#F3F6FF", "#A9B7DA"
TYRES = {"SOFT": "#FF2B47", "MEDIUM": YELLOW, "HARD": "#F4F6FA", "INTERMEDIATE": "#35C46A",
         "WET": "#3F8CFF", "UNKNOWN": "#9AA6B8"}

_AXIS = dict(gridcolor="#26355F", zerolinecolor="#26355F", linecolor="#26355F", tickfont_color=MUTED)
pio.templates["night"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=INK, family="Saira, sans-serif", size=14),
    colorway=[RED, YELLOW, BLUE, "#27E0CB", INK, "#FF8000", "#B18CFF", "#35C46A"],
    xaxis=_AXIS, yaxis=_AXIS, legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.02, yanchor="bottom", title_text=""),
    hoverlabel=dict(bgcolor="#14224A", bordercolor="#3B4F8A", font_color=INK),
    margin=dict(t=44, r=12, b=48, l=56),
))
pio.templates.default = "plotly_dark+night"


def shell(pages: dict, current) -> None:
    """Draw what every page shares: styles, the moving track, and the navigation."""
    st.html(f"<style>{(NIGHT / 'theme.css').read_text()}</style>")
    with st.container(key="track"):
        scene = (NIGHT / "scene.html").read_text().replace("/*CAR*/", (NIGHT / "car.js").read_text())
        components.html(scene, height=600)
    with st.container(key="nav"):
        st.html('<div class="brand">F1 Pit Strategy</div>')
        for i, (label, page) in enumerate(pages.items()):
            with st.container(key=f"{'on' if page is current else 'nav'}{i}"):
                st.page_link(page, label=label)
        moving = st.toggle("Motion", value=True)
        # The track looks for this class to know when to stand still.
        st.html(f'<span class="{"night-moving" if moving else "night-still"}"></span>')


def hero(title: str, lead: str = "", tall: bool = False) -> None:
    lead = f"<p>{escape(lead)}</p>" if lead else ""
    st.html(f'<div class="hero{" tall" if tall else ""}"><h1>{escape(title)}</h1>{lead}</div>')


def deck():
    """The solid panel that holds the working part of a page."""
    return st.container(key="deck")


def facts(items: dict) -> None:
    cells = "".join(f"<div><span>{escape(str(k))}</span><b>{escape(str(v))}</b></div>" for k, v in items.items())
    st.html(f'<div class="facts">{cells}</div>')


def chart(fig, **kwargs):
    # theme=None keeps Streamlit's chart theme off. It still fills any background that is only set in the template.
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    return st.plotly_chart(fig, theme=None, use_container_width=True, config={"displayModeBar": False}, **kwargs)


def _ints(values) -> list:
    return [None if pd.isna(v) else round(float(v)) for v in values]


def _percent(value):
    return None if pd.isna(value) else round(float(value) * 100, 1)


def replay_data(race: str, laps: pd.DataFrame, alert: float) -> dict:
    """Per-driver lap lists for the replay. Needs a ``pit_probability`` column."""
    drivers = []
    for code, d in laps.groupby("driver"):
        d = d.sort_values("lap_number")
        drivers.append({
            "code": code, "team": d["team"].iloc[0], "lap": _ints(d["lap_number"]), "pos": _ints(d["position"]),
            "tyre": "".join(c[0] if c in TYRES else "U" for c in d["compound"].astype(str)),
            "life": _ints(d["tyre_life"]), "score": [_percent(v) for v in d["pit_probability"]],
            "pit": _ints(d.loc[d["pit_in_time"].notna(), "lap_number"]),
        })
    return {"name": race, "laps": int(laps["lap_number"].max()),
            "alert": _percent(alert), "drivers": drivers}


def replay(race: str, laps: pd.DataFrame, alert: float) -> None:
    data = json.dumps(replay_data(race, laps, alert), separators=(",", ":")).replace("<", "\\u003c")
    components.html((NIGHT / "replay.html").read_text().replace("/*RACE*/", data), height=640)
