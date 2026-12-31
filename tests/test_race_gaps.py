import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.race_gaps import GAP_COLUMNS, RIVAL_COLUMNS, add_race_gap_features, lap_end_seconds


def _race():
    """Three cars 5 s apart, 90 s laps. B stops on lap 2 and loses 20 s."""
    rows = []
    for i, driver in enumerate("ABC"):
        for lap in range(1, 7):
            lost = 20 if driver == "B" and lap > 2 else 0
            rows.append({"year": 2025, "race_name": "R", "driver": driver, "lap_number": lap,
                         "lap_start_time_seconds": 90 * (lap - 1) + 5 * i + lost, "lap_time_seconds": 90.0,
                         "pit_in_time": "x" if driver == "B" and lap == 2 else None})
    return pd.DataFrame(rows)


def test_gaps_and_rival_stops():
    out = add_race_gap_features(_race()).set_index(["driver", "lap_number"])
    assert out.loc[("C", 1), "gap_ahead"] == 5
    assert out.loc[("A", 1), "gap_ahead"] == 60  # the leader has no car ahead
    assert out.loc[("A", 1), "gap_behind"] == 60 and out.loc[("A", 2), "gap_behind"] == 5
    # B's stop lap ends 25 s after A's lap 2 ends, so A only knows about it one lap later.
    assert out["field_pitted_share"].loc["A"].tolist() == [0, 0, .5, .5, .5, .5]
    assert out.loc[("B", 3), "stops_vs_field"] == 1
    # Next to B at the end of lap 1, so C sees it on lap 4 (three laps back).
    assert out.loc[("C", 4), "neighbour_stopped"] == 1
    assert out.loc[("A", 6), "recent_stops_share"] == 0


def test_features_use_nothing_that_happens_later():
    path = PROJECT_ROOT / "data/processed/2025/laps_all_tracks.csv"
    laps = pd.read_csv(path)
    laps = laps[laps["race_name"].isin(["Monaco", "Canada"])].reset_index(drop=True)
    laps["lap_end"] = lap_end_seconds(laps)
    full = add_race_gap_features(laps)
    for i in laps.sample(25, random_state=0).index:
        row = laps.loc[i]
        known = laps[(laps["race_name"] == row["race_name"]) & (laps["lap_end"] <= row["lap_end"])]
        # Keep every driver in the field, so the shares have the same number of rivals.
        first = laps[(laps["race_name"] == row["race_name"]) & (laps["lap_number"] == 1)]
        again = add_race_gap_features(pd.concat([known, first]).drop_duplicates(["driver", "lap_number"]))
        got = again[(again["driver"] == row["driver"]) & (again["lap_number"] == row["lap_number"])].iloc[0]
        for column in GAP_COLUMNS + RIVAL_COLUMNS:
            assert got[column] == full.loc[i, column], (i, column)
