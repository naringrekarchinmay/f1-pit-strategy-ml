# Data Dictionary — Combined 2025 Multi-Track Lap Dataset

This dictionary documents the **standardized snake_case schema** produced by the
reusable loader (`src/data/load_fastf1_data.py`) and combined by the all-tracks
builder (`src/data/build_all_tracks_dataset.py`) into
`data/processed/2025/laps_all_tracks.csv`. The 2023 and 2024 files have the same schema and come from
[OpenF1](https://openf1.org/) via `src/data/load_openf1_data.py` (CC BY-NC-SA 4.0).

Conventions:
- **Type** is the logical type in the saved CSV (`int`, `float`, `string`, `bool`, `datetime`).
- **Required** = always present in the schema (filled with NA if the source lacks it). **Optional** = present only when the session provides it (weather block).
- **Origin**: `raw` = taken directly from a FastF1 field; `derived` = computed; `metadata` = added by the loader.
- **ML use** = likely usefulness as a future modeling feature.

---

## Core columns (required)

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `year` | Championship season (e.g. 2025) | int | Required | metadata | Yes (grouping) |
| `round_number` | Calendar round number of the event | int | Required | metadata (`session.event['RoundNumber']`) | Yes (track ordering) |
| `race_name` | Display race name (spec calendar name, e.g. `Monaco`) | string | Required | metadata | Yes (grouping) |
| `track_name` | Circuit / event name from FastF1 (`EventName`/`Location`) | string | Required | metadata | Yes (track identity) |
| `session_type` | Session code (`R`, `Q`, `FP1`, …) | string | Required | metadata | Yes (filter) |
| `driver` | Driver three-letter abbreviation (e.g. `VER`) | string | Required | raw (`Driver`) | Yes |
| `team` | Constructor / team name | string | Required | raw (`Team`) | Yes |
| `lap_number` | Lap index within the session | int | Required | raw (`LapNumber`) | Yes |

## Timing columns

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `lap_time` | Lap time as a string (HH:MM:SS.sss) | string | Required | raw (`LapTime`) | Indirect (use seconds) |
| `lap_time_seconds` | Lap time in seconds | float | Required | derived (`LapTime.total_seconds()`) | Yes (target) |
| `lap_start_time_seconds` | Session time (seconds) at which the lap started; join key for weather | float | Required (NA if absent) | derived (`LapStartTime`) | Indirect (weather join) |
| `sector_1_time` | Sector 1 time in seconds | float | Required (NA if absent) | derived (`Sector1Time`) | Yes |
| `sector_2_time` | Sector 2 time in seconds | float | Required (NA if absent) | derived (`Sector2Time`) | Yes |
| `sector_3_time` | Sector 3 time in seconds | float | Required (NA if absent) | derived (`Sector3Time`) | Yes |

## Tire and stint columns

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `compound` | Tyre compound (`SOFT`/`MEDIUM`/`HARD`/`INTERMEDIATE`/`WET`) | string | Required | raw (`Compound`) | Yes |
| `tyre_life` | Laps completed on the current tyre set | float | Required | raw (`TyreLife`) | Yes (degradation) |
| `stint` | Stint number for the driver. In the combined file it is recounted under the stop rule below (1 plus the counted stops before this lap). `race_laps.csv` keeps FastF1's value. | float | Required | raw (`Stint`), recounted in the combined file | Yes |
| `fresh_tyre` | Whether the tyre set started fresh | bool | Required | raw (`FreshTyre`) | Yes |

## Pit-related columns

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `pit_in_time` | Timestamp the car entered the pit lane (string). In the combined file, blank for pit lane visits that do not count as stops. | string | Required (NA if no stop) | raw (`PitInTime`), filtered by the stop rule | Indirect |
| `pit_out_time` | Timestamp the car exited the pit lane (string). In the combined file, blank unless an earlier counted stop exists. | string | Required (NA if no stop) | raw (`PitOutTime`), filtered by the stop rule | Indirect |
| `pit_in_lap` | `lap_number` if this lap is a counted pit-in lap, else NA | float | Required (derived) | derived | Yes (strategy) |
| `pit_out_lap` | `lap_number` if this lap is a pit-out lap after a counted stop, else NA | float | Required (derived) | derived | Yes (strategy) |
| `is_pit_lap` | True if the lap has a counted pit-in or a pit-out after a counted stop. Under the stop rule it reads the next lap, so it carries a little hindsight. | bool | Required (derived) | derived | Yes |
| `pit_stop_count` | Cumulative number of counted pit stops for the driver up to and including this lap | int | Required (derived) | derived | Yes (strategy) |

### Stop rule (combined file only)

`build_all_tracks_dataset.py` (`drop_false_stops`) keeps a pit-in as a stop unless:

- it is the driver's last recorded lap of the race, or
- the safety car or a red flag (track status 4 or 5) was out on this lap or the next, and the car
  came out on the same compound, one lap older.

Non-stops are blanked in `pit_in_time`, `pit_in_lap`, and the pit-out columns.
`pit_stop_count` and `stint` are recounted from the stops that remain. In the
combined file, pit-in records fall from 841 to 728 (Canada 83 to 33, Australia 82
to 39). The per-race `race_laps.csv` files keep the raw FastF1 records.

## Race condition columns

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `track_status` | FastF1 track-status code(s) for the lap (e.g. `1`=clear, `2`=yellow, `4`=SC, `6`/`7`=VSC) | string | Required | raw (`TrackStatus`) | Yes |
| `safety_car_or_vsc_flag` | True if `track_status` indicates SC (`4`) or VSC (`6`/`7`) | bool | Required (derived) | derived | Yes (pace context) |
| `position` | Track position at the end of the lap | float | Required | raw (`Position`) | Yes |

## Weather columns (optional — present only when session provides weather)

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `air_temp` | Air temperature (°C) | float | Optional | raw (`AirTemp`) | Yes |
| `track_temp` | Track surface temperature (°C) | float | Optional | raw (`TrackTemp`) | Yes |
| `humidity` | Relative humidity (%) | float | Optional | raw (`Humidity`) | Maybe |
| `pressure` | Air pressure (mbar) | float | Optional | raw (`Pressure`) | Maybe |
| `rainfall` | Whether rain was recorded | bool | Optional | raw (`Rainfall`) | Yes |
| `wind_speed` | Wind speed (m/s) | float | Optional | raw (`WindSpeed`) | Maybe |
| `wind_direction` | Wind direction (degrees) | float | Optional | raw (`WindDirection`) | Maybe |

> Weather is saved to a separate per-race file (`weather.csv`) keyed by time, because
> FastF1 weather samples are time-series and do not map one-to-one to laps. The lap
> dataset stays lap-grained; feature engineering joins weather onto it.

### Columns added to `model_ready_all_tracks.csv` by the weather join

The join takes the latest reading from the same race at or before
`lap_start_time_seconds`. The deployed model does not use these columns.

| Column | Meaning | Type |
|---|---|---|
| `air_temp` | Air temperature (°C) at the joined reading | float |
| `track_temp` | Track surface temperature (°C) | float |
| `humidity` | Relative humidity (%) | float |
| `rainfall` | 1 if rain was recorded, else 0 | float |
| `wind_speed` | Wind speed (m/s) | float |
| `weather_time_seconds` | Session time of the reading used (audit column, not a feature) | float |
| `weather_status` | `joined`, `no_lap_start_time` or `no_prior_reading` | string |

### Race gap columns added to `model_ready_all_tracks.csv`

From `src/features/race_gaps.py`. They use only what had happened when the driver finished the lap.

| Column | Meaning | Type |
|---|---|---|
| `gap_ahead` | Seconds to the car one place ahead at the end of this lap (60 if none or more) | float |
| `gap_behind` | Seconds to the car one place behind at the end of the lap before (60 if none or more) | float |
| `field_pitted_share` | Share of rivals that have stopped | float |
| `stops_vs_field` | Own stops minus the rivals' average | float |
| `recent_stops_share` | Share of rivals that stopped since this driver began the lap two before this one | float |
| `neighbour_stopped` | 1 if a car one place either side three laps ago has stopped since the same point | int |

## Metadata columns

| Column | Meaning | Type | Required | Origin | ML use |
|---|---|---|---|---|---|
| `source` | Data source identifier (`fastf1` or `openf1`) | string | Required | metadata | No (provenance) |
| `source_file` | Path of the per-race output CSV this row came from | string | Required | metadata | No (provenance) |
| `created_at` | UTC timestamp when the row was generated | datetime | Required | metadata | No (provenance) |
