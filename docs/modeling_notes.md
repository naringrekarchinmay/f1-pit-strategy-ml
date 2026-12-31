# Modeling Notes

## Target

`will_pit_next_3_laps` — for each driver-lap, **1** if that driver makes a pit
stop within the next 3 laps, else **0**. Stops come from FastF1 `pit_in_time`,
filtered by the stop rule below. The current lap is excluded from the look-ahead,
so the target is never trivially self-predicting.

Class balance (2025, all tracks): ~**7.9% positive** (2,109 of 26,689 laps).

### What counts as a stop

A pit lane visit is a stop unless one of these holds
(`drop_false_stops` in `src/data/build_all_tracks_dataset.py`, applied when the
combined dataset is built):

- It is the driver's last recorded lap of the race.
- The safety car (track status 4) was out on this lap or the next, and the car
  came out on the same compound, one lap older. The field was following the
  safety car through the pit lane.

The rule reads the next lap's tyres and track status, so it uses a little
hindsight. A pit-out with no earlier counted stop is cleared too. `pit_stop_count`
and `stint` are then recounted from the stops that remain.

Effect on the combined file: pit-in records fall from 841 to 728. Canada goes
from 83 to 33 and Australia from 82 to 39. The per-race `race_laps.csv` files keep
the raw records.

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
describes the current lap, so a prediction is made once that lap has ended. Under
the stop rule above, it also depends on the next lap.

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
| Logistic Regression, uncalibrated, alert at 0.5 | 0.76 | 0.20 | 0.63 | 0.31 | 0.75 |
| Random Forest, alert at 0.5 | 0.90 | 0.21 | 0.06 | 0.09 | 0.71 |
| Gradient Boosting, alert at 0.5 | 0.90 | 0.19 | 0.05 | 0.08 | 0.76 |
| **Logistic Regression, deployed** (calibrated, alert at training pit rate 7.7%) | 0.72 | 0.19 | 0.67 | **0.29** | 0.75 |

The first three rows are from `outputs/reports/global_model_metrics.csv`. The last
row is from `outputs/reports/deployed_model_metrics.csv`. Calibration is a
monotone rescaling, so ROC-AUC is the same for both logistic rows.

Best model by F1 before calibration: **logistic regression** (saved to
`models/global/pit_strategy_model.pkl`). High tree-model accuracy is mostly the
majority class; F1/recall show the real difficulty.

## What drives predictions

Permutation importance (computed on a sample of all laps, including training
races) ranks **race progress** features highest: `lap_percentage`, then
`lap_number`. Three pit-history features score the same and come next:
`laps_since_last_pit`, `laps_since_pit` and `current_stint_lap`. Then `total_laps`
and `is_pit_lap`. Safety-car/VSC flags contribute weakly. In other words, *when*
in the race a lap occurs and how long a driver has been on the current stint
matter most; track-status flags are secondary for this target.

## Weather experiment

`src/models/compare_weather.py` trains all three models with and without weather
on identical rows and folds. The rule for adopting weather was written into the
script before the first run: for logistic regression, the mean per-race
difference in both F1 and ROC-AUC had to be more than two standard errors above
zero. Neither was.

| Logistic regression, mean over 24 races | Without | With | Difference | Interval (2 std. errors) |
|---|---|---|---|---|
| F1 | 0.283 | 0.273 | -0.010 | -0.024 to 0.004 |
| ROC-AUC | 0.801 | 0.801 | 0.000 | -0.005 to 0.005 |

These are means of per-race scores, so they are not directly comparable with the
pooled scores in the results table above. The folds share training data, so the
intervals are probably too narrow. Random forest ROC-AUC improved (+0.017, 0.001
to 0.033, better in 17 of 24 races) while its F1 fell (-0.080, -0.137 to -0.022).
Full numbers are in `outputs/reports/weather_grouped_cv_summary.csv`,
`weather_grouped_cv_per_race.csv` and `weather_single_split_metrics.csv`.

One possible reason for the weak result is that weather changes little within a
race, so it can act as a label for the race. That was not tested.

## Calibration and the alert rule (saved model)

The saved model uses `class_weight="balanced"`. That weighting makes the rare pit
class look as common as the rest, so the raw scores run far too high. On the
corrected stops, the uncalibrated model averages 36.1% on the six held-out races
when a stop follows 8.7% of laps. Its Brier score is 0.188, against 0.079 for
always predicting the training pit rate.

**Fix.** Sigmoid (Platt) scaling, fitted on leave-one-race-out scores from the 18
training races only. No held-out race takes part in the fit. The calibration is
recorded in `models/global/model_metadata.json`.

The candidates and the choice rule are in `src/models/compare_calibration.py`
(output: `outputs/reports/calibration_comparison.csv`). Each candidate is scored
on the training races, one race left out at a time. The lowest pooled Brier score
wins, unless a simpler candidate is within 0.0005 of it. On the corrected stops the
rule picked isotonic (Brier 0.0671 against 0.0690 for sigmoid). Sigmoid was kept
anyway, for reasons that use training races only:

- Isotonic had the lower Brier score in 11 of 18 training races, close to a coin
  toss. Log loss was level (0.2537 and 0.2535).
- It ranked laps worse (ROC-AUC 0.714 against 0.734) because it gives many laps the
  same score.
- Its highest score is 1.0, which would tell people a stop is certain.

Isotonic was not scored on the held-out races, so its held-out result is unknown.

**Alert rule.** A lap is flagged when its score is at or above the training pit
rate, 7.7%. A calibrated score rarely passes 0.5, so the alert means "more likely
than usual", not "a stop is likely". The rule was fixed in advance and not tuned.

**Before and after** (`outputs/reports/calibration_benchmark.csv`, held-out races;
F1 at the alert threshold):

| Model | Average score | Observed rate | Brier | ROC-AUC | F1 |
|---|---|---|---|---|---|
| Old model, old stops | 36.1% | 8.9% | 0.190 | 0.697 | 0.242 |
| Old model, corrected stops | 36.1% | 8.7% | 0.188 | 0.710 | 0.243 |
| New model (calibrated), corrected stops | 6.9% | 8.7% | 0.077 | 0.748 | 0.290 |
| Constant training rate, corrected stops | 7.7% | 8.7% | 0.079 | 0.500 | n/a (no alert) |

![Calibration before and after](../outputs/figures/calibration_before_after.png)

The calibrated model beats the constant rate on 5 of 6 held-out races and loses
Monaco (`outputs/reports/calibration_benchmark_by_race.csv`). The Brier gain is
small and not settled on six races (see [limitations](limitations.md)).

**Threshold sweep, for comparison.** `src/models/evaluate_thresholds.py` picked a
threshold of 0.11 as the best F1 on the training races. On the six held-out races
it scored a pooled F1 of 0.236, against 0.290 for the alert rule
(`outputs/reports/threshold_test_by_race.csv`). The app uses the alert rule.

Per-race F1 at the alert threshold runs from 0.172 (Monaco) to 0.480 (Abu Dhabi)
(`outputs/reports/race_level_model_metrics.csv`).

**Calibration limits.** Scores above 30% run too high. In the 34%, 44% and 55%
bins of `outputs/reports/calibration_curve.csv`, the observed rate is 10.5%, 7.1%
and 4.8%. Late laps also run high; see [limitations](limitations.md).

**A more complex model was rejected.** Boosted trees with pace and tyre rule
features were tried over 12 rounds. They did better on the training races
(left-out ROC-AUC 0.827 against 0.733) and worse on the held-out races (0.734
against 0.748), so the calibrated logistic model stays. The rules and results are
in `docs/superpowers/plans/2026-12-30-better-predictions.md`.
