"""Load past seasons from OpenF1 into the same per-race CSVs as the FastF1 loader.

FastF1's source has needed a paid F1 TV login since October 2026. OpenF1
(https://openf1.org) is free from 2023 on; its data is CC BY-NC-SA 4.0. Raw
answers are kept in ``data/cache/openf1`` so each file is downloaded once.

CLI::

    python src/data/load_openf1_data.py --year 2024

Outputs:
    data/processed/<year>/<race>/race_laps.csv and weather.csv
    data/processed/<year>/laps_all_tracks.csv
    outputs/reports/all_tracks_build_summary_<year>.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_all_tracks_dataset import (  # noqa: E402
    REPORTS_DIR,
    SUMMARY_COLUMNS,
    combine_race_files,
)
from src.data.load_fastf1_data import (  # noqa: E402
    _SC_VSC_CODES,
    CACHE_DIR,
    EVENT_NAME_ALIASES,
    STANDARD_LAP_COLUMNS,
    STANDARD_WEATHER_COLUMNS,
    save_race_outputs,
)

logger = logging.getLogger("load_openf1_data")

API = "https://api.openf1.org/v1/"
RAW_DIR = CACHE_DIR / "openf1"
# OpenF1 lost part of some races. Above this share of missing laps a race is left out.
MAX_MISSING_LAPS = 0.05
ENDPOINTS = ["drivers", "laps", "stints", "pit", "race_control", "weather"]

# OpenF1 circuit name -> the race name used in this project.
RACE_BY_CIRCUIT = {
    "Melbourne": "Australia", "Shanghai": "China", "Suzuka": "Japan", "Sakhir": "Bahrain",
    "Jeddah": "Saudi Arabia", "Miami": "Miami", "Imola": "Emilia Romagna",
    "Monte Carlo": "Monaco", "Catalunya": "Spain", "Montreal": "Canada",
    "Spielberg": "Austria", "Silverstone": "Great Britain", "Spa-Francorchamps": "Belgium",
    "Hungaroring": "Hungary", "Zandvoort": "Netherlands", "Monza": "Italy",
    "Baku": "Azerbaijan", "Singapore": "Singapore", "Austin": "United States",
    "Mexico City": "Mexico City", "Interlagos": "São Paulo", "Las Vegas": "Las Vegas",
    "Lusail": "Qatar", "Yas Marina Circuit": "Abu Dhabi",
    "Madring": "Madrid", "Kuala Lumpur": "Kuala Lumpur",
}


def fetch(endpoint: str, path: Path, **params) -> list[dict]:
    """Return an OpenF1 answer, from ``path`` if it was saved before."""
    if path.is_file():
        return json.loads(path.read_text())
    url = f"{API}{endpoint}?{urllib.parse.urlencode(params)}"
    for _ in range(6):
        time.sleep(2.1)  # the free tier allows 30 requests a minute
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                logger.warning("Retrying %s: %s", url, exc)
                time.sleep(15)
                continue
            body = b"[]"  # OpenF1 answers 404 when it holds no rows
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.warning("Retrying %s: %s", url, exc)
            time.sleep(15)
            continue
        rows = json.loads(body)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return rows
    raise ConnectionError(f"OpenF1 did not answer: {url}")


def track_status_timeline(race_control: pd.DataFrame) -> list[tuple[pd.Timestamp, str]]:
    """Turn race control messages into (time, FastF1 track status code) changes.

    1 clear, 2 yellow, 4 safety car, 5 red flag, 6 virtual safety car, 7 its end.
    """
    timeline = [(pd.Timestamp.min.tz_localize("UTC"), "1")]
    yellow_sectors: set = set()
    neutral = None  # red flag, safety car or virtual safety car in force
    for m in race_control.sort_values("date", kind="stable").itertuples():
        text = str(m.message).upper()
        if m.category == "SafetyCar" and "DEPLOYED" in text:
            neutral = "6" if "VIRTUAL" in text or "VSC" in text else "4"
        elif m.category == "SafetyCar" and "ENDING" in text:
            neutral = "7"
        elif m.flag == "RED" or text.startswith("RED FLAG"):  # 2026 gives only the text
            neutral = "5"
        elif m.scope == "Track" and m.flag in ("CLEAR", "GREEN"):
            neutral, yellow_sectors = None, set()
        elif m.flag in ("YELLOW", "DOUBLE YELLOW"):
            yellow_sectors.add(m.sector)
        elif m.flag == "CLEAR":
            yellow_sectors.discard(m.sector)
        code = neutral or ("2" if yellow_sectors else "1")
        if code != timeline[-1][1]:
            timeline.append((m.date, code))
    return timeline


def pit_entries(raw: dict[str, list[dict]]) -> pd.DataFrame:
    """Return one row per pit entry: driver, lap and time.

    Some races have no pit list. The pit-out flag on the next lap records the same
    stops (they agree in every 2025 race compared), so it fills the gaps. It also
    overrules listed entries on the wrong lap, or from before the race (both seen in 2026).
    """
    pit_out = {(lap["driver_number"], lap["lap_number"]): lap["is_pit_out_lap"] for lap in raw["laps"]}
    listed = [(p["driver_number"], p["lap_number"], p["date"]) for p in raw["pit"]
              if pit_out.get((p["driver_number"], p["lap_number"] + 1), True)]
    flagged = [(lap["driver_number"], lap["lap_number"] - 1, lap["date_start"]) for lap in raw["laps"]
               if lap["is_pit_out_lap"] and lap["lap_number"] > 1]
    pits = pd.DataFrame(listed + flagged, columns=["driver_number", "lap_number", "date"])
    pits = pits.drop_duplicates(["driver_number", "lap_number"])
    pits["pit_in"] = pd.to_datetime(pits["date"], format="ISO8601", utc=True)
    return pits.drop(columns="date")


def tyres_by_lap(stints: list[dict], pits: pd.DataFrame, total_laps: int) -> pd.DataFrame:
    """Give each driver's laps the tyres they were on.

    OpenF1's stint start is sometimes one lap early, so a stint is taken to start
    on the lap after the pit entry that began it.
    """
    rows = []
    for driver in {s["driver_number"] for s in stints}:
        own = sorted((s for s in stints if s["driver_number"] == driver and s["lap_start"] is not None),
                     key=lambda s: s["stint_number"])
        after_pit = sorted(pits.loc[pits["driver_number"] == driver, "lap_number"] + 1)
        if len(after_pit) == len(own) - 1:
            starts = [1, *after_pit]
        else:  # e.g. tyres changed under a red flag: use the nearest pit entry, if one is close
            starts = [min((p for p in after_pit if abs(p - s["lap_start"]) <= 1),
                          key=lambda p: abs(p - s["lap_start"]), default=s["lap_start"]) for s in own]
        for s, first, following in zip(own, starts, [*starts[1:], total_laps + 1]):
            rows += [(driver, lap, s["compound"], s["tyre_age_at_start"], lap - first, s["stint_number"])
                     for lap in range(first, following)]
    return pd.DataFrame(rows, columns=["driver_number", "lap_number", "compound", "age_at_start",
                                       "laps_done", "stint"]).drop_duplicates(["driver_number", "lap_number"])


def missing_lap_share(laps: pd.DataFrame) -> float:
    """Share of laps absent between each driver's first lap and last lap."""
    last = laps.groupby("driver")["lap_number"].max().sum()
    return 1 - len(laps) / last


def standardize_laps(raw: dict[str, list[dict]], year: int, round_number: int, race: str) -> pd.DataFrame:
    """Convert one race's raw OpenF1 answers to :data:`STANDARD_LAP_COLUMNS`."""
    drivers = pd.DataFrame(raw["drivers"]).drop_duplicates("driver_number").set_index("driver_number")
    control = pd.DataFrame(raw["race_control"])
    control["date"] = pd.to_datetime(control["date"], format="ISO8601", utc=True)
    laps = (pd.DataFrame(raw["laps"]).drop_duplicates(["driver_number", "lap_number"])
            .sort_values(["driver_number", "lap_number"]).reset_index(drop=True))
    laps["start"] = pd.to_datetime(laps["date_start"], format="ISO8601", utc=True)
    by_driver = laps.groupby("driver_number")
    duration = pd.to_timedelta(laps["lap_duration"], unit="s")
    # A lap ends when the next one starts. A missing start is the end of the lap before.
    laps["start"] = laps["start"].fillna(by_driver["start"].shift() + duration.groupby(laps["driver_number"]).shift())
    laps["start"] = laps["start"].fillna(laps.groupby("lap_number")["start"].transform("min"))
    # Leave out cool-down laps: past the race distance, or started after the flag.
    flag = control[control["flag"] == "CHEQUERED"]
    distance = (flag["lap_number"].min() if len(flag)
                else laps.loc[laps["lap_duration"].notna(), "lap_number"].max())
    laps = laps[(laps["lap_number"] <= distance) & ~(laps["start"] >= flag["date"].min())].reset_index(drop=True)
    duration = pd.to_timedelta(laps["lap_duration"], unit="s")
    by_driver = laps.groupby("driver_number")
    next_lap = by_driver["lap_number"].shift(-1) == laps["lap_number"] + 1
    end = by_driver["start"].shift(-1).where(next_lap).fillna(laps["start"] + duration)

    pits = pit_entries(raw)
    laps = laps.merge(tyres_by_lap(raw["stints"], pits, int(laps["lap_number"].max())),
                      on=["driver_number", "lap_number"], how="left")

    laps = laps.merge(pits, on=["driver_number", "lap_number"], how="left")
    after_pit = laps.groupby("driver_number")["pit_in"].shift()

    timeline = track_status_timeline(control)
    starts = [t for t, _ in timeline] + [pd.Timestamp.max.tz_localize("UTC")]

    def codes(lap_start, lap_end) -> str:
        lap_end = lap_start if pd.isna(lap_end) else lap_end
        seen = [c for (t, c), until in zip(timeline, starts[1:]) if t <= lap_end and until >= lap_start]
        return "".join(dict.fromkeys(seen)) or "1"

    clock_zero = pd.to_datetime(pd.DataFrame(raw["weather"])["date"], format="ISO8601", utc=True).min()
    out = pd.DataFrame(index=laps.index)
    out["driver"] = laps["driver_number"].map(drivers["name_acronym"])
    out["team"] = laps["driver_number"].map(drivers["team_name"])
    out["lap_number"] = laps["lap_number"].astype(float)
    out["lap_time"] = duration.astype("string")
    out["lap_time_seconds"] = laps["lap_duration"]
    out["lap_start_time_seconds"] = (laps["start"] - clock_zero).dt.total_seconds()
    for i in (1, 2, 3):
        out[f"sector_{i}_time"] = laps[f"duration_sector_{i}"]
    out["compound"] = laps["compound"].where(laps["compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]))
    out["tyre_life"] = laps["age_at_start"] + laps["laps_done"] + 1
    out["stint"] = laps["stint"]
    out["fresh_tyre"] = laps["age_at_start"] == 0
    out["pit_in_time"] = (laps["pit_in"] - clock_zero).astype("string")
    out["pit_out_time"] = (after_pit - clock_zero).astype("string")
    out["pit_in_lap"] = laps["lap_number"].where(laps["pit_in"].notna())
    out["pit_out_lap"] = laps["lap_number"].where(after_pit.notna())
    out["is_pit_lap"] = laps["pit_in"].notna() | after_pit.notna()
    out["pit_stop_count"] = laps["pit_in"].notna().groupby(laps["driver_number"]).cumsum()
    out["track_status"] = [codes(a, b) for a, b in zip(laps["start"], end)]
    out["safety_car_or_vsc_flag"] = out["track_status"].apply(lambda s: any(c in s for c in _SC_VSC_CODES))
    out["position"] = end.groupby(laps["lap_number"]).rank(method="first")
    return _add_race_columns(out, year, round_number, race).reindex(columns=STANDARD_LAP_COLUMNS)


def standardize_weather(raw: list[dict], year: int, round_number: int, race: str) -> pd.DataFrame:
    """Convert raw OpenF1 weather to :data:`STANDARD_WEATHER_COLUMNS`."""
    w = pd.DataFrame(raw)
    date = pd.to_datetime(w["date"], format="ISO8601", utc=True)
    out = w.rename(columns={"air_temperature": "air_temp", "track_temperature": "track_temp"})
    out["time"] = (date - date.min()).astype("string")
    out["rainfall"] = w["rainfall"].astype(float) > 0
    return _add_race_columns(out, year, round_number, race).reindex(columns=STANDARD_WEATHER_COLUMNS)


def _add_race_columns(df: pd.DataFrame, year: int, round_number: int, race: str) -> pd.DataFrame:
    return df.assign(year=year, round_number=round_number, race_name=race,
                     track_name=EVENT_NAME_ALIASES.get(race.lower(), race), session_type="R", source="openf1",
                     created_at=datetime.now(timezone.utc).isoformat())


def load_season(year: int) -> list[tuple[int, str, dict]]:
    """Return ``(round, race name, raw answers)`` for every race held in a season."""
    sessions = [s for s in fetch("sessions", RAW_DIR / f"sessions_{year}.json", year=year, session_name="Race")
                if not s["is_cancelled"]]
    sessions.sort(key=lambda s: s["date_start"])
    season = []
    for round_number, s in enumerate(sessions, start=1):
        key = s["session_key"]
        raw = {e: fetch(e, RAW_DIR / str(key) / f"{e}.json", session_key=key) for e in ENDPOINTS}
        season.append((round_number, RACE_BY_CIRCUIT[s["circuit_short_name"]], raw))
    return season


def main() -> None:
    """Command-line entry point: build one season from OpenF1."""
    parser = argparse.ArgumentParser(description="Build one past season from OpenF1.")
    parser.add_argument("--year", type=int, required=True, choices=[2023, 2024, 2026],
                        help="Season year (2025 stays on the FastF1 data)")
    year = parser.parse_args().year
    rows = []
    for round_number, race, raw in load_season(year):
        laps = standardize_laps(raw, year, round_number, race)
        missing = missing_lap_share(laps)
        if missing > MAX_MISSING_LAPS:
            logger.warning("Leaving out %d %s: %.0f%% of laps missing", year, race, 100 * missing)
            rows.append({"year": year, "race_name": race, "session_type": "R", "status": "skipped",
                         "rows_loaded": 0, "output_path": "", "error_message": f"{missing:.0%} of laps missing"})
            continue
        paths = save_race_outputs(laps, standardize_weather(raw["weather"], year, round_number, race), year, race)
        rows.append({"year": year, "race_name": race, "session_type": "R", "status": "success",
                     "rows_loaded": len(laps), "output_path": paths["laps_path"], "error_message": ""})
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    combine_race_files(summary, year)
    summary.to_csv(REPORTS_DIR / f"all_tracks_build_summary_{year}.csv", index=False)


if __name__ == "__main__":
    main()
