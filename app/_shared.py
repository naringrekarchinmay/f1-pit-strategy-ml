"""Shared helpers for the multi-track Streamlit dashboard.

All loaders degrade gracefully: if an artifact is missing they return an empty
DataFrame / ``None`` instead of raising, so the app stays usable before the
modeling steps have been run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Make the project importable from any page (so `import src...` works under
# Streamlit, whose working directory is the app folder).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODEL_DIR = PROJECT_ROOT / "models" / "global"

# Default season (used only when no processed data is found at all).
YEAR = 2025


def available_years() -> list[int]:
    """Discover every season with a combined laps dataset under data/processed."""
    years = []
    if PROCESSED_DIR.is_dir():
        for child in sorted(PROCESSED_DIR.iterdir()):
            if child.is_dir() and child.name.isdigit() and (child / "laps_all_tracks.csv").is_file():
                years.append(int(child.name))
    return years or [YEAR]


@st.cache_data(show_spinner=False)
def safe_read_csv(path_str: str) -> pd.DataFrame:
    """Read a CSV if it exists, else return an empty DataFrame."""
    path = Path(path_str)
    if path.is_file():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _load_all_years(filename: str) -> pd.DataFrame:
    """Concatenate ``data/processed/<year>/<filename>`` across all seasons.

    This keeps the dashboard (and its Year filter) honest and future-proof: add
    another season's data and it appears automatically, with no code change.
    """
    frames = []
    for year in available_years():
        df = safe_read_csv(str(PROCESSED_DIR / str(year) / filename))
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_laps() -> pd.DataFrame:
    """Load the combined all-track laps dataset across every available season."""
    return _load_all_years("laps_all_tracks.csv")


@st.cache_data(show_spinner=False)
def load_model_ready() -> pd.DataFrame:
    """Load the model-ready dataset across every available season."""
    return _load_all_years("model_ready_all_tracks.csv")


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the trained global model, or None if not present."""
    path = MODEL_DIR / "pit_strategy_model.pkl"
    if path.is_file():
        try:
            return joblib.load(path)
        except Exception:
            return None
    return None


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    """Load model metadata JSON, or empty dict if not present."""
    path = MODEL_DIR / "model_metadata.json"
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def sidebar_filters(df: pd.DataFrame) -> dict:
    """Render sidebar filters for the given laps frame and return selections."""
    st.sidebar.header("Filters")
    filters: dict = {}
    if df.empty:
        st.sidebar.info("No data loaded yet.")
        return filters

    def _multiselect(label, col):
        if col in df.columns:
            opts = sorted(x for x in df[col].dropna().unique())
            return st.sidebar.multiselect(label, opts)
        return []

    filters["year"] = _multiselect("Year", "year")
    filters["race_name"] = _multiselect("Race", "race_name")
    filters["driver"] = _multiselect("Driver", "driver")
    filters["team"] = _multiselect("Team", "team")
    filters["compound"] = _multiselect("Tyre compound", "compound")
    filters["stint"] = _multiselect("Stint", "stint")
    filters["track_status"] = _multiselect("Track status", "track_status")
    return filters


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply non-empty multiselect filters to the frame."""
    if df.empty or not filters:
        return df
    out = df
    for col, selected in filters.items():
        if selected and col in out.columns:
            out = out[out[col].isin(selected)]
    return out


def dataset_status() -> dict:
    """Summarize which artifacts are present (for the overview page)."""
    return {
        "laps": not load_laps().empty,
        "model_ready": not load_model_ready().empty,
        "model": (MODEL_DIR / "pit_strategy_model.pkl").is_file(),
        "metadata": (MODEL_DIR / "model_metadata.json").is_file(),
    }
