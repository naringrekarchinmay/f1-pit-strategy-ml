# F1 Pit Strategy ML — 2025 Season

[![CI](https://github.com/naringrekarchinmay/f1-pit-strategy-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/naringrekarchinmay/f1-pit-strategy-ml/actions/workflows/ci.yml)

This project analyzes Formula 1 race strategy across the **2025 season** using
[FastF1](https://docs.fastf1.dev/) data. It expands from a Monaco-focused
prototype into a reusable **multi-track machine learning pipeline** for studying
pit-stop timing, tyre-stint behaviour, track-status impact, and race-specific
strategy differences.

> ⚠️ **Honest scope:** the predictions here are **exploratory and educational**.
> This is not professional race-strategy software, and the model is a modest
> baseline (see [Limitations](docs/limitations.md)).

## Problem statement & motivation

Pit strategy is one of the biggest levers a team controls during a race. *When*
a driver pits — driven by tyre degradation, stint length, track position, and
safety-car/VSC windows — can decide the result. This project asks a focused,
learnable version of that question:

> **Can we predict, from information available *up to the current lap*, whether a
> driver will pit within the next 3 laps?** (target: `will_pit_next_3_laps`)

## Project evolution: Monaco → all tracks

- **Original case study (preserved):** a Monaco 2025 lap-time analysis with
  notebooks, tyre-degradation study, and a Monaco lap-time model. The notebooks
  and data remain in `notebooks/` and `data/raw/2025_monaco_*`. The Monaco model
  files are not committed.
- **Now:** a reusable pipeline that loads *any* 2025 race into a standardized
  schema, builds a combined dataset, engineers leakage-safe features, trains a
  **race-aware** pit-prediction model, and surfaces everything in a multi-page
  dashboard.

## Data source

[FastF1](https://docs.fastf1.dev/) (lap timing, tyre/stint, pit, track-status,
and weather data). Races are resolved to an **exact calendar round** to avoid
ambiguous name matching (an early bug had mapped "Great Britain" to the Austrian
GP — see [modeling notes](docs/modeling_notes.md)).

## Project workflow

See [docs/project_workflow.md](docs/project_workflow.md) for the full diagram.

```text
FastF1 → load_fastf1_data → build_all_tracks_dataset → build_features
       → train_global_model → {track_comparison, explain_model} → Streamlit
```

## Repository structure

```text
f1-pit-strategy-ml/
├── app/
│   ├── streamlit_app.py            # multi-track dashboard entry
│   ├── _shared.py                  # cached loaders + sidebar filters
│   ├── _night.py                   # night-race look: track, navigation, replay
│   ├── night/                      # 3D car, track scene, replay and CSS
│   └── views/                      # home + 5 dashboard pages
├── data/
│   ├── raw/                        # FastF1 raw (incl. original Monaco CSVs)
│   └── processed/2025/
│       ├── <race>/race_laps.csv    # per-race standardized laps + weather.csv
│       ├── laps_all_tracks.csv     # combined all-track laps
│       └── model_ready_all_tracks.csv
├── models/
│   └── global/                     # pit_strategy_model.pkl + metadata
├── notebooks/                      # original Monaco notebooks (01–05)
├── outputs/
│   ├── figures/{track_comparison,explainability}/ + global model figures
│   └── reports/                    # metrics + markdown summaries
├── src/
│   ├── data/                       # load_fastf1_data, build_all_tracks_dataset
│   ├── features/                   # build_features
│   ├── models/                     # train, explain, compare_weather, evaluate_thresholds, compare_calibration, benchmark_calibration
│   └── analysis/                   # track_comparison
├── tests/                          # pytest suite
└── docs/                           # data dictionary, workflow, modeling, limitations
```

## Dataset structure

The standardized lap schema (30 columns) is documented in
[docs/data_dictionary.md](docs/data_dictionary.md). The combined 2025 dataset
(`data/processed/2025/laps_all_tracks.csv`) covers **24 races, ~26,700 laps, 21
drivers**.

## Feature engineering

`src/features/build_features.py` turns the combined laps into a model-ready
dataset with **leakage-safe** features only (race context, position, tyre/stint,
past-only pit history, track-status flags). It also joins weather onto each lap
for the experiment below; the deployed model does not use those columns. See
[docs/modeling_notes.md](docs/modeling_notes.md) for the full feature list and
the columns explicitly excluded to prevent leakage.

## Modeling approach & race-aware validation

Baselines: **Logistic Regression**, **Random Forest**, **Gradient Boosting**.

**Validation is race-aware:** we use `GroupShuffleSplit` on `race_name`, holding
*entire races* out of training. We deliberately avoid plain random row splitting,
which leaks within-race correlations and inflates scores. Headline numbers are
reported on held-out races only.

### Results (held-out races)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression, uncalibrated, alert at 0.5 | 0.76 | 0.20 | 0.63 | 0.31 | 0.75 |
| Random Forest, alert at 0.5 | 0.90 | 0.21 | 0.06 | 0.09 | 0.71 |
| Gradient Boosting, alert at 0.5 | 0.90 | 0.19 | 0.05 | 0.08 | 0.76 |
| **Logistic Regression, deployed** (calibrated, alert at training pit rate) | 0.72 | 0.19 | 0.67 | **0.29** | 0.75 |

The target is imbalanced: about 7.9% of laps are followed by a stop within three
laps. High tree-model accuracy therefore mostly reflects the majority class. F1
and recall show the real difficulty. These are honest, modest baselines, not a
solved problem. The first three rows pool the 6 held-out races
(`outputs/reports/global_model_metrics.csv`). The last row is the deployed model at
its alert threshold (`outputs/reports/deployed_model_metrics.csv`).

Logistic regression therefore has two F1 values: 0.31 before calibration and 0.29
after. Calibration rescales the scores without changing their order, so ROC-AUC is
the same for both.

### Weather did not clearly help

Each lap gets the latest reading from its own race at or before the lap start:
air temperature, track temperature, humidity, rainfall and wind speed. All
26,689 laps found a reading, so no lap was missing a start time or started
before the first reading (`outputs/reports/weather_join_summary.csv`).

Same split, with and without weather:

| Model | F1 without | F1 with | ROC-AUC without | ROC-AUC with |
|---|---|---|---|---|
| Logistic Regression | 0.31 | 0.24 | 0.75 | 0.72 |
| Random Forest | 0.09 | 0.08 | 0.71 | 0.73 |
| Gradient Boosting | 0.08 | 0.05 | 0.76 | 0.75 |

One split of 6 races is thin evidence, so the comparison was repeated holding out
each of the 24 races in turn, with the same folds for both versions. Differences
are with minus without, per race:

| Model | Metric | Mean difference | Std. dev. | Races better / worse / tied |
|---|---|---|---|---|
| Logistic Regression | F1 | -0.010 | 0.035 | 9 / 15 / 0 |
| Logistic Regression | ROC-AUC | +0.000 | 0.012 | 9 / 15 / 0 |
| Random Forest | F1 | -0.080 | 0.140 | 5 / 15 / 4 |
| Random Forest | ROC-AUC | +0.017 | 0.039 | 17 / 7 / 0 |
| Gradient Boosting | F1 | +0.021 | 0.109 | 7 / 9 / 8 |
| Gradient Boosting | ROC-AUC | -0.003 | 0.033 | 9 / 15 / 0 |

The deployed model stays without weather. The one clear gain is random forest
ROC-AUC (+0.017, better in 17 of 24 races), but its F1 got clearly worse at the
default threshold, and it is not the deployed model. Nothing was tuned for either
version.

### Calibration and the alert rule

The saved model uses `class_weight="balanced"`, which makes the rare pit class
look as common as the rest. The raw scores therefore run far too high. The
old saved model averages 36.1% on the six held-out races, but a stop follows 8.7%
of laps on the corrected data. Its Brier score is 0.188, against 0.079 for
always predicting the training pit rate.

The fix is sigmoid (Platt) scaling, fitted on leave-one-race-out scores from the
18 training races only. The held-out races take no part in the fit.

The app raises an alert when a lap's score is at or above the training pit rate,
7.7%. A calibrated score rarely passes 0.5, so the alert means "more likely than
usual", not "a stop is likely". The rule was fixed in advance and not tuned.

| Model (held-out races) | Average score | Observed rate | Brier | ROC-AUC | F1 |
|---|---|---|---|---|---|
| Old model, old stops | 36.1% | 8.9% | 0.190 | 0.697 | 0.242 |
| Old model, corrected stops | 36.1% | 8.7% | 0.188 | 0.710 | 0.243 |
| New model (calibrated), corrected stops | 6.9% | 8.7% | 0.077 | 0.748 | 0.290 |
| Constant training rate, corrected stops | 7.7% | 8.7% | 0.079 | 0.500 | n/a |

F1 is at the alert threshold. The constant-rate row has no alert.
(`outputs/reports/calibration_benchmark.csv`)

![Calibration before and after](outputs/figures/calibration_before_after.png)

What this does not show:

- The Brier gain over the constant rate is small (0.077 against 0.079), and it is
  not settled on six races. Resampling the six races puts the difference between
  -0.0054 and +0.0031. The model wins 5 of 6 races and loses Monaco.
- Scores above 30% run too high, and so do the last few laps of a race. See
  [limitations](docs/limitations.md).
- A more complex model was tried over 12 rounds. Boosted trees with pace and tyre
  features did better on the training races (left-out ROC-AUC 0.827 against
  0.733) and worse on the six held-out races (0.734 against 0.748). It was
  rejected, and the calibrated logistic model stays.

## How grouped validation caught a duplicated Grand Prix

An early build asked FastF1 for "Great Britain" by name and got the Austrian
Grand Prix, so one race was in the data twice under two names. Holding out whole
races did not stop this, because the grouping goes by name. One copy landed in
training and the other in the held-out set, where it got a perfect F1. A perfect
score is not believable for this problem, and that is what gave the duplicate
away. The cause and fix are recorded in commit
`abba647`. The outputs from before the fix were not committed. Races are now
resolved to an exact calendar round. No automated test yet checks for two races
with identical laps.

## False pit stops in the source data

The stop counts looked wrong. Canada had 83 pit-in records and Australia had 82,
too many for their fields. The pit-lap flag also jumped in the first rounds of the
model work. Checking the records showed two kinds of false stop:

- The field following the safety car through the pit lane, several laps in a row,
  on the same tyres (Canada laps 66 to 69, Australia laps 2 to 4).
- Cars entering the pits on their last recorded lap (21 more records).

The combined dataset now drops a pit-in as a stop in these cases and keeps the
rest. Pit-in records fall from 841 to 728. Canada goes from 83 to 33 and Australia
from 82 to 39. Stop counts and stints are recounted from the stops that remain.
The per-race files keep the raw records.

The first version of the rule did not check the safety car. It also dropped 12
real Miami stops, where the tyre data is wrong, so the rule now also asks for a
safety car. Five false stops remain in Australia (ALB, STR and LAW, laps 2 to 4).
The source data resets tyre age there, so the rule cannot see them.

## Key findings from track comparison

- **Most pit stops per driver:** Spain (2.8 on average), Australia (2.4), Qatar
  (2.2). Canada is no longer in the top five once the false stops are removed.
- **Longest average stints:** Singapore (28.6 laps), Hungary (27.9), Mexico City
  (26.9).
- Compound usage and pit-timing distributions vary strongly by circuit; see
  [outputs/reports/track_comparison_summary.md](outputs/reports/track_comparison_summary.md)
  and figures in `outputs/figures/track_comparison/`.

## Explainability summary

Permutation importance ranks **race-progress** features highest: `lap_percentage`,
then `lap_number`. Three pit-history features score the same and come next:
`laps_since_last_pit`, `laps_since_pit` and `current_stint_lap`. Then come
`total_laps` and `is_pit_lap`. Safety-car/VSC flags contribute weakly for this target. The permutation scores were computed on
a sample of all laps, including training races. Full write-up:
[outputs/reports/model_explainability_summary.md](outputs/reports/model_explainability_summary.md).

## Streamlit dashboard

```bash
streamlit run app/streamlit_app.py
```

A 3D car drives through a night track behind every page. The Model Predictions
page replays any 2025 race lap by lap, with the model's pit score for each driver.
The car needs WebGL and loads three.js from cdnjs; without them the pages still
work on a plain background. The Motion switch stops the scenery.

Pages: **Home**, **Project Overview**, **Track Explorer**, **Strategy Comparison**,
**Model Predictions**, **Explainability**. The app degrades gracefully — if an
artifact (model, metrics, figures) is missing it shows guidance instead of
crashing.

## How to run the pipeline

`requirements.txt` is enough for the dashboard and the tests.
`requirements-pipeline.txt` adds FastF1 and SHAP for data collection and
analysis.

```bash
pip install -r requirements-pipeline.txt

# Build per-race + combined laps
python src/data/load_fastf1_data.py --year 2025 --race Monaco --session R
python src/data/build_all_tracks_dataset.py --year 2025 --session R

# Feature engineering + training
python src/features/build_features.py --year 2025 --target-window 3
python src/models/train_global_model.py --year 2025 --target will_pit_next_3_laps

# Analysis + explainability
python src/analysis/track_comparison.py --year 2025
python src/models/explain_model.py --year 2025
python src/models/compare_weather.py --year 2025       # takes several minutes
python src/models/evaluate_thresholds.py --year 2025
python src/models/compare_calibration.py --year 2025
python src/models/benchmark_calibration.py --year 2025

# Dashboard
streamlit run app/streamlit_app.py
```

## How to run tests

```bash
pip install -r requirements.txt pytest==8.3.4
pytest
```

CI runs the same commands on every push and pull request. The tests do not use
the network.

The suite covers race-name normalization, the standardized schema, feature
engineering (target logic, track-status flags, pit history, leakage guards),
race-aware splitting, model fitting on a small sample, data-quality checks on
the generated datasets, the weather join, threshold helpers, loading the saved
model, and a render check of every dashboard page.

## Deploying to Streamlit Community Cloud

The repo is prepared for it but is not deployed. Point a new app at
`app/streamlit_app.py` and choose Python 3.12. The root `requirements.txt` and
the committed data, model and reports are all it needs.

## Limitations

Summarized in [docs/limitations.md](docs/limitations.md). Highlights: modest
predictive performance, an imbalanced target, scores that run high at the top and
on late laps, pit detection dependent on FastF1 timing, and a single season with no
cross-season validation. **Not** strategy software.

## Future improvements

- Cross-season training/validation.
- Late-lap and high-score calibration, and the gradient boosting ranking, tested on more seasons.
- Per-track or track-group models, and a pit-window recommendation layer.
- Richer dashboard prediction views.

## Tools

Python · FastF1 · pandas · NumPy · scikit-learn · SHAP · Matplotlib ·
Plotly · Streamlit · joblib · pytest
