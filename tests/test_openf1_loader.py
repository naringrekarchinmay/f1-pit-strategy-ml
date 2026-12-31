"""The OpenF1 converter: track status, tyre stints and stops."""
import pandas as pd
import pytest

from src.data.load_openf1_data import (
    missing_lap_share,
    pit_entries,
    standardize_laps,
    track_status_timeline,
    tyres_by_lap,
)


def _control(*rows):
    df = pd.DataFrame(rows, columns=["date", "category", "flag", "scope", "sector", "message"])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def test_track_status_follows_race_control():
    day = "2024-01-01T10:0"
    timeline = track_status_timeline(_control(
        (day + "0:00", "Flag", "YELLOW", "Sector", 3, "YELLOW IN TRACK SECTOR 3"),
        (day + "0:10", "Flag", "YELLOW", "Sector", 4, "YELLOW IN TRACK SECTOR 4"),
        (day + "0:20", "Flag", "CLEAR", "Sector", 3, "CLEAR IN TRACK SECTOR 3"),
        (day + "1:00", "SafetyCar", None, None, None, "SAFETY CAR DEPLOYED"),
        (day + "2:00", "Flag", "CLEAR", "Sector", 4, "CLEAR IN TRACK SECTOR 4"),
        (day + "2:30", "SafetyCar", None, None, None, "SAFETY CAR IN THIS LAP"),
        (day + "3:00", "Flag", "CLEAR", "Track", None, "TRACK CLEAR"),
        (day + "4:00", "SafetyCar", None, None, None, "VIRTUAL SAFETY CAR DEPLOYED"),
        (day + "5:00", "SafetyCar", None, None, None, "VIRTUAL SAFETY CAR ENDING"),
        (day + "6:00", "Flag", "RED", "Track", None, "RED FLAG"),
        (day + "7:00", "Flag", "GREEN", "Track", None, "GREEN LIGHT - PIT EXIT OPEN"),
    ))
    assert "".join(code for _, code in timeline) == "124167" + "51"


def _stint(n, start, end, compound, age=0):
    return {"driver_number": 1, "stint_number": n, "lap_start": start, "lap_end": end,
            "compound": compound, "tyre_age_at_start": age}


def test_a_stint_starts_on_the_lap_after_the_pit_entry():
    # OpenF1 says the second stint starts on lap 3, but the car only pitted on lap 3.
    tyres = tyres_by_lap([_stint(1, 1, 2, "HARD"), _stint(2, 3, 5, "SOFT", 2)],
                         pd.DataFrame({"driver_number": [1], "lap_number": [3]}), 5)
    assert tyres["compound"].tolist() == ["HARD"] * 3 + ["SOFT"] * 2
    assert (tyres["age_at_start"] + tyres["laps_done"] + 1).tolist() == [1, 2, 3, 3, 4]


def test_a_tyre_change_without_a_pit_entry_keeps_openf1s_lap():
    tyres = tyres_by_lap([_stint(1, 1, 2, "HARD"), _stint(2, 3, 4, "SOFT")],
                         pd.DataFrame({"driver_number": [], "lap_number": []}), 4)
    assert tyres["compound"].tolist() == ["HARD", "HARD", "SOFT", "SOFT"]


@pytest.mark.parametrize("pit_list", [[{"driver_number": 1, "lap_number": 2, "date": "2024-01-01T10:02:55+00:00"}], []])
def test_standardize_laps_marks_the_stop_and_drops_laps_after_the_finish(pit_list):
    laps = [{"driver_number": 1, "lap_number": n, "date_start": f"2024-01-01T10:0{n}:00+00:00", "lap_duration": 60.0,
             "duration_sector_1": 20, "duration_sector_2": 20, "duration_sector_3": 20,
             "is_pit_out_lap": n == 3} for n in (1, 2, 3, 4)]
    out = standardize_laps({
        "drivers": [{"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull Racing"}],
        "laps": laps, "stints": [_stint(1, 1, 2, "HARD"), _stint(2, 3, 3, "SOFT")],
        "pit": pit_list,
        "race_control": [{"date": "2024-01-01T10:04:01+00:00", "category": "Flag", "flag": "CHEQUERED", "lap_number": 3,
                          "scope": "Track", "sector": None, "message": "CHEQUERED FLAG"}],
        "weather": [{"date": "2024-01-01T10:00:00+00:00"}],
    }, 2024, 1, "Monaco")
    assert out["lap_number"].tolist() == [1, 2, 3]
    assert out["pit_in_time"].notna().tolist() == [False, True, False]
    assert out["pit_out_time"].notna().tolist() == [False, False, True]
    assert out["compound"].tolist() == ["HARD", "HARD", "SOFT"]
    assert out["track_status"].tolist() == ["1", "1", "1"]


def test_missing_lap_share_sees_a_gap():
    assert missing_lap_share(pd.DataFrame({"driver": "VER", "lap_number": [1, 2, 9, 10]})) == 0.6


def test_red_flag_given_only_as_text_counts():
    timeline = track_status_timeline(_control(
        ("2026-01-01T10:00:00", "Other", None, None, None, "RED FLAG - RACE SUSPENDED"),
        ("2026-01-01T10:01:00", "Flag", "CLEAR", "Track", None, "TRACK CLEAR"),
        ("2026-01-01T10:02:00", "Other", None, None, None, "INCIDENT INVOLVING CAR 6 NOTED - RED FLAG INFRINGEMENT"),
    ))
    assert [code for _, code in timeline] == ["1", "5", "1"]


def test_the_pit_out_flag_overrules_a_listed_entry_on_the_wrong_lap():
    laps = [{"driver_number": 1, "lap_number": n, "date_start": f"2026-01-01T10:0{n}:00+00:00",
             "is_pit_out_lap": n == 3} for n in range(1, 7)]
    listed = [{"driver_number": 1, "lap_number": n, "date": "2026-01-01T10:02:55+00:00"} for n in (5, 6)]
    # Lap 5 is wrong: lap 6 did not start from the pits. Lap 6 is the last one, so it can't be checked.
    assert sorted(pit_entries({"laps": laps, "pit": listed})["lap_number"]) == [2, 6]
