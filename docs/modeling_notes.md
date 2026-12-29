# Modeling Notes

## Target

`will_pit_next_3_laps` — for each driver-lap, **1** if that driver makes a pit
stop within the next 3 laps, else **0**. Pit events are detected from FastF1
`pit_in_time`. The current lap is excluded from the look-ahead, so the target is
never trivially self-predicting.

Class balance (2025, all tracks): ~**8.5% positive** (2,271 of 26,689 laps).

## Leakage avoidance

Features use **current-and-past** lap information only. The following columns are
explicitly excluded from features (`LEAKAGE_COLUMNS` in
`src/features/build_features.py`): `lap_time`, `pit_in_time`, `pit_out_time`,
`pit_in_lap`, `pit_out_lap`, `source`, `source_file`, `created_at`.

`pit_stop_count_so_far` counts pit-ins *strictly before* the current lap, so it
cannot reveal whether the current lap is a pit lap.

A data bug was caught by held-out scoring: FastF1 had resolved "Great Britain"
to the Austrian GP, duplicating a race under a second name. Grouping by race name
could not keep the two copies on the same side of the split, and the result was a
perfect held-out F1 (recorded in commit `abba647`; the outputs from before the fix
were not committed). Fixed by resolving races to exact calendar rounds.

Two smaller caveats remain. `total_laps` and `lap_percentage` come from the laps
actually run, which is only known after a race that is shortened. `is_pit_lap`
describes the current lap, so a prediction is made once that lap has ended.

## Features (leakage-safe)

- **Race context:** `round_number`, `lap_number`, `total_laps`, `lap_percentage`
- **Position:** `position`, `position_change`
- **Tyre / stint:** `compound`, `tyre_life`, `stint`, `fresh_tyre`,
  `laps_since_pit`, `current_stint_lap`
- **Pit history (past only):** `is_pit_lap`, `pit_stop_count_so_far`,
  `has_pitted`, `laps_since_last_pit`
- **Track condition:** `is_green_flag`, `is_safety_car`, `is_vsc`,
  `safety_car_or_vsc_flag`

**Weather (tested, not deployed):** `air_temp`, `track_temp`, `humidity`,
`rainfall`, `wind_speed`. Each lap takes the latest reading from its own race at
or before `lap_start_time_seconds`, never a later one. A lap with no start time,
or one that starts before the first reading, keeps missing values and says why in
`weather_status`. In the 2025 data both counts are zero
(`outputs/reports/weather_join_summary.csv`). Missing values would be filled with
the training fold median.

`compound` is one-hot encoded; numeric features are passed through (logistic
regression is additionally standard-scaled in a pipeline).

## Validation

**Race-aware** via `GroupShuffleSplit(test_size=0.25)` on `race_name` — whole
races are held out. Headline metrics use this split; the weather comparison also
holds out each of the 24 races in turn. Plain random row splitting is
deliberately avoided.

## Baselines & results (held-out races)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.72 | 0.16 | 0.50 | **0.24** | 0.70 |
| Random Forest | 0.90 | 0.25 | 0.07 | 0.11 | 0.69 |
| Gradient Boosting | 0.89 | 0.22 | 0.07 | 0.11 | 0.72 |

Best model by F1: **logistic regression** (saved to
`models/global/pit_strategy_model.pkl`). High tree-model accuracy is mostly the
majority class; F1/recall show the real difficulty.

## What drives predictions

Permutation importance (computed on a sample of all laps, including training
races) ranks **race progress** features highest:
`lap_percentage`, `lap_number`, `stint`, `pit_stop_count_so_far`, `total_laps`.
Safety-car/VSC flags contribute weakly. In other words, *when* in the race a lap
occurs and how far into a stint a driver is matter most; track-status flags are
secondary for this target.

## Weather experiment

`src/models/compare_weather.py` trains all three models with and without weather
on identical rows and folds. The rule for adopting weather was written into the
script before the first run: for logistic regression, the mean per-race
difference in both F1 and ROC-AUC had to be more than two standard errors above
zero. Neither was.

| Logistic regression, mean over 24 races | Without | With | Difference | Interval (2 std. errors) |
|---|---|---|---|---|
| F1 | 0.259 | 0.254 | -0.005 | -0.015 to 0.005 |
| ROC-AUC | 0.771 | 0.770 | -0.001 | -0.004 to 0.002 |

These are means of per-race scores, so they are not directly comparable with the
pooled scores in the results table above. The folds share training data, so the
intervals are probably too narrow. Random forest ROC-AUC improved (+0.030, 0.009
to 0.051, better in 20 of 24 races) while its F1 fell (-0.081, -0.131 to -0.032).
Full numbers are in `outputs/reports/weather_grouped_cv_summary.csv`,
`weather_grouped_cv_per_race.csv` and `weather_single_split_metrics.csv`.

One possible reason for the weak result is that weather changes little within a
race, so it can act as a label for the race. That was not tested.

## Threshold and calibration (saved model)

`src/models/evaluate_thresholds.py` picks a threshold from leave-one-race-out
predictions within the 18 training races, then scores the saved model on the 6
held-out races.

| Pooled held-out races | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Default | 0.50 | 0.160 | 0.500 | 0.242 |
| Chosen on training races | 0.67 | 0.167 | 0.253 | 0.201 |

The chosen threshold looked better on the training races (F1 0.287 against 0.257)
and did not carry over. Per-race results are in
`outputs/reports/threshold_test_by_race.csv`. At 0.5, race F1 ranges from 0.104
(Qatar) to 0.463 (Great Britain).

Calibration on held-out races (`outputs/reports/calibration_summary.csv` and
`calibration_curve.csv`): Brier score 0.190, against 0.081 for a constant
prediction at the training pit rate. The model overstates pit probability, which
is expected with `class_weight="balanced"`. In the highest bin the mean prediction
is 0.956 and the observed rate is 0.102, so very high scores are not more
reliable. No recalibration was applied.
