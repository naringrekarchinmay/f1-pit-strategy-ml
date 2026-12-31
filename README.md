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
│   └── pages/                      # home + 5 dashboard pages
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
│   ├── models/                     # train, explain, compare_weather, evaluate_thresholds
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
| Logistic Regression | 0.72 | 0.16 | 0.50 | **0.24** | 0.70 |
| Random Forest | 0.90 | 0.25 | 0.07 | 0.11 | 0.69 |
| Gradient Boosting | 0.89 | 0.22 | 0.07 | 0.11 | 0.72 |

The target is imbalanced (~8.5% positive), so high tree-model accuracy mostly
reflects the majority class. F1/recall show the real difficulty — these are
honest, modest baselines, not a solved problem. These numbers pool the 6
held-out races (`outputs/reports/global_model_metrics.csv`). Logistic regression
is the deployed model.

### Weather did not clearly help

Each lap gets the latest reading from its own race at or before the lap start:
air temperature, track temperature, humidity, rainfall and wind speed. All
26,689 laps found a reading, so no lap was missing a start time or started
before the first reading (`outputs/reports/weather_join_summary.csv`).

Same split, with and without weather:

| Model | F1 without | F1 with | ROC-AUC without | ROC-AUC with |
|---|---|---|---|---|
| Logistic Regression | 0.242 | 0.215 | 0.697 | 0.672 |
| Random Forest | 0.113 | 0.110 | 0.694 | 0.703 |
| Gradient Boosting | 0.109 | 0.022 | 0.719 | 0.716 |

One split of 6 races is thin evidence, so the comparison was repeated holding out
each of the 24 races in turn, with the same folds for both versions. Differences
are with minus without, per race:

| Model | Metric | Mean difference | Std. dev. | Races better / worse / tied |
|---|---|---|---|---|
| Logistic Regression | F1 | -0.005 | 0.024 | 6 / 18 / 0 |
| Logistic Regression | ROC-AUC | -0.001 | 0.008 | 8 / 16 / 0 |
| Random Forest | F1 | -0.081 | 0.121 | 5 / 16 / 3 |
| Random Forest | ROC-AUC | +0.030 | 0.051 | 20 / 4 / 0 |
| Gradient Boosting | F1 | +0.024 | 0.129 | 9 / 8 / 7 |
| Gradient Boosting | ROC-AUC | -0.012 | 0.051 | 10 / 14 / 0 |

The deployed model stays without weather. The one clear gain is random forest
ROC-AUC, but its F1 got clearly worse at the default threshold, and it is not
the deployed model. Nothing was tuned for either version.

### Threshold and calibration

A threshold of 0.67 maximised F1 on out-of-fold predictions from the 18 training
races. On the 6 held-out races it did worse than 0.5: pooled F1 fell from 0.242
to 0.201 and recall from 0.500 to 0.253. The app still uses 0.5.

The probabilities are badly calibrated. The Brier score on held-out races is
0.190, against 0.081 for always predicting the training pit rate. The mean
predicted probability is 36.1% and the observed pit rate is 8.9%. The logistic
model uses balanced class weights, which pushes probabilities up, so treat its
output as a ranking score and not as the chance of a pit stop.

![Calibration curve](outputs/figures/calibration_curve_global.png)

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

## Key findings from track comparison

- **Most pit stops per driver:** Australia (~4.8 — a wet, chaotic race), Canada
  (~4.2), Spain (~2.9).
- **Longest average stints:** Singapore (~28.6 laps), Hungary (~27.9), Mexico
  City (~26.9).
- Compound usage and pit-timing distributions vary strongly by circuit; see
  [outputs/reports/track_comparison_summary.md](outputs/reports/track_comparison_summary.md)
  and figures in `outputs/figures/track_comparison/`.

## Explainability summary

Permutation importance ranks **race-progress** features highest — `lap_percentage`,
`lap_number`, `stint`, `pit_stop_count_so_far`, `total_laps`. Safety-car/VSC
flags contribute weakly for this target. The permutation scores were computed on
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
predictive performance, an imbalanced target, poorly calibrated probabilities,
pit detection dependent on FastF1 timing, and a single season with no
cross-season validation. **Not** strategy software.

## Future improvements

- Cross-season training/validation.
- Recalibrate the probabilities, using training races only.
- Per-track or track-group models, and a pit-window recommendation layer.
- Richer dashboard prediction views.

## Tools

Python · FastF1 · pandas · NumPy · scikit-learn · SHAP · Matplotlib ·
Plotly · Streamlit · joblib · pytest
