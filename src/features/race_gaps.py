"""Gaps between cars and rivals' stops, as known when a driver finishes a lap.

Rules: docs/superpowers/plans/2026-12-31-race-gaps-and-alerts.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GAP_COLUMNS = ["gap_ahead", "gap_behind"]
RIVAL_COLUMNS = ["field_pitted_share", "stops_vs_field", "recent_stops_share", "neighbour_stopped"]
MAX_GAP = 60.0  # seconds; also stands for "no car there"

RACE_GAP_COLUMNS = GAP_COLUMNS + RIVAL_COLUMNS

_RACE = ["year", "race_name"]


def lap_end_seconds(df: pd.DataFrame) -> pd.Series:
    """When each lap ended: the driver's next lap start, or start plus lap time on the last one."""
    laps = df.sort_values([*_RACE, "driver", "lap_number"])
    next_start = laps.groupby([*_RACE, "driver"])["lap_start_time_seconds"].shift(-1)
    typical = laps.groupby(_RACE)["lap_time_seconds"].transform("median")
    own = laps["lap_start_time_seconds"] + laps["lap_time_seconds"].fillna(typical)
    return next_start.fillna(own).reindex(df.index)


def _one_race(race: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=race.index)
    order = race.sort_values(["lap_number", "lap_end"])
    lap = order.groupby("lap_number")
    out["gap_ahead"] = lap["lap_end"].diff()
    neighbours = pd.DataFrame({
        "driver": order["driver"], "lap_number": order["lap_number"], "behind_gap": -lap["lap_end"].diff(-1),
        "ahead": lap["driver"].shift(1), "behind": lap["driver"].shift(-1),
    }).set_index(["driver", "lap_number"])

    def earlier(column: str, laps_back: int) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([race["driver"], race["lap_number"] - laps_back])
        return neighbours[column].reindex(keys).to_numpy()

    out["gap_behind"] = earlier("behind_gap", 1)
    out[GAP_COLUMNS] = out[GAP_COLUMNS].clip(0, MAX_GAP).fillna(MAX_GAP)

    now = race["lap_end"].to_numpy()
    window_start = race.groupby("driver")["lap_start_time_seconds"].shift(2).fillna(-np.inf).to_numpy()
    stop_ends = {d: np.sort(g.loc[g["pit_in_time"].notna(), "lap_end"].to_numpy())
                 for d, g in race.groupby("driver")}
    # Stops finished by now, and by the window start: one column per driver.
    done = np.column_stack([np.searchsorted(ends, now, side="right") for ends in stop_ends.values()])
    before = np.column_stack([np.searchsorted(ends, window_start, side="right") for ends in stop_ends.values()])
    column = {d: i for i, d in enumerate(stop_ends)}
    own = race["driver"].map(column).to_numpy()
    rows = np.arange(len(race))
    rivals = max(len(column) - 1, 1)
    out["field_pitted_share"] = ((done > 0).sum(1) - (done[rows, own] > 0)) / rivals
    out["stops_vs_field"] = done[rows, own] - (done.sum(1) - done[rows, own]) / rivals
    recent = done > before
    out["recent_stops_share"] = (recent.sum(1) - recent[rows, own]) / rivals
    out["neighbour_stopped"] = 0
    for side in ("ahead", "behind"):
        who = pd.Series(earlier(side, 3)).map(column)
        found = who.notna().to_numpy()
        out.loc[found, "neighbour_stopped"] |= recent[rows[found], who[found].astype(int)].astype(int)
    return out


def add_race_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add :data:`GAP_COLUMNS` and :data:`RIVAL_COLUMNS`. Row order is kept."""
    df = df.drop(columns=RACE_GAP_COLUMNS, errors="ignore").reset_index(drop=True)
    timed = df if "lap_end" in df.columns else df.assign(lap_end=lap_end_seconds(df))
    return df.join(pd.concat([_one_race(race) for _, race in timed.groupby(_RACE)]))
