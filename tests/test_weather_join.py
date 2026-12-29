"""Tests for the backward-only lap/weather join."""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import (
    FEATURE_COLUMNS,
    WEATHER_COLUMNS,
    add_weather_features,
)
from src.models.train_global_model import select_features


def _weather(race, readings):
    """``readings`` is [(seconds, air_temp)]."""
    return pd.DataFrame(
        {
            "year": 2025,
            "race_name": race,
            "time": [str(pd.Timedelta(seconds=s)) for s, _ in readings],
            "air_temp": [t for _, t in readings],
            "track_temp": 40.0,
            "humidity": 50.0,
            "rainfall": False,
            "wind_speed": 1.0,
        }
    )


def _laps(rows):
    """``rows`` is [(race_name, lap_start_time_seconds)]."""
    return pd.DataFrame(
        {
            "year": 2025,
            "race_name": [r for r, _ in rows],
            "lap_start_time_seconds": [s for _, s in rows],
        }
    )


def test_uses_latest_reading_at_or_before_lap_start():
    weather = _weather("A", [(100.5, 20.0), (160.0, 21.0), (161.0, 99.0)])
    out = add_weather_features(_laps([("A", 159.0), ("A", 160.0)]), weather)
    # 159 s must not see the 160 s reading; 160 s sees it but not the 161 s one.
    assert out["air_temp"].tolist() == [20.0, 21.0]
    assert out["weather_time_seconds"].tolist() == [100.5, 160.0]
    assert out["weather_status"].tolist() == ["joined", "joined"]


def test_lap_before_first_reading_is_not_backfilled():
    out = add_weather_features(_laps([("A", 50.0)]), _weather("A", [(100.0, 20.0)]))
    assert out[WEATHER_COLUMNS].isna().all(axis=None)
    assert out["weather_status"].tolist() == ["no_prior_reading"]


def test_missing_lap_start_time_is_flagged():
    out = add_weather_features(
        _laps([("A", float("nan")), ("A", 200.0)]), _weather("A", [(100.0, 20.0)])
    )
    assert out["weather_status"].tolist() == ["no_lap_start_time", "joined"]
    assert out[WEATHER_COLUMNS].iloc[0].isna().all()


def test_races_never_cross_and_row_order_is_preserved():
    weather = pd.concat([_weather("B", [(10.0, 30.0)]), _weather("A", [(500.0, 20.0)])])
    laps = _laps([("A", 600.0), ("B", 600.0), ("A", 400.0)])
    out = add_weather_features(laps, weather)
    assert out["race_name"].tolist() == ["A", "B", "A"]
    assert out["air_temp"].tolist()[:2] == [20.0, 30.0]
    # Race B has an earlier reading, but it must not leak into race A.
    assert out["weather_status"].iloc[2] == "no_prior_reading"


def test_weather_is_opt_in_for_the_model():
    assert not set(WEATHER_COLUMNS) & set(FEATURE_COLUMNS)
    df = add_weather_features(_laps([("A", 200.0)]), _weather("A", [(100.0, 20.0)]))
    df["lap_number"] = 1
    df["will_pit_next_3_laps"] = 0
    assert not set(WEATHER_COLUMNS) & set(select_features(df)[2])
    assert set(WEATHER_COLUMNS) <= set(select_features(df, WEATHER_COLUMNS)[2])


def test_committed_dataset_never_uses_a_later_reading():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/2025/model_ready_all_tracks.csv")
    joined = df[df["weather_status"] == "joined"]
    assert len(joined) > 0
    assert (joined["weather_time_seconds"] <= joined["lap_start_time_seconds"]).all()
