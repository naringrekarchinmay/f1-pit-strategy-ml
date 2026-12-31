# F1 Pit Strategy ML

[![CI](https://github.com/naringrekarchinmay/f1-pit-strategy-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/naringrekarchinmay/f1-pit-strategy-ml/actions/workflows/ci.yml)

This project analyzes Formula 1 race strategy across the **2025 season** using
[FastF1](https://docs.fastf1.dev/) data, with a model trained on 2023 to 2025. It expands from a Monaco-focused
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

The 2023 and 2024 seasons are used for training and testing only, and 2026 for testing only. They come from
[OpenF1](https://openf1.org/), converted to this project's format, because FastF1's source has needed a paid F1 TV
login since October 2026. The 2025 data now rebuilds only from a local FastF1 cache.

**Data licence:** OpenF1 data is [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): non-commercial
use, with credit, shared under the same licence. That covers `data/processed/2023/`, `data/processed/2024/` and `data/processed/2026/`, which
were changed from the original by the conversion and the stop rule.

## Project workflow

See [docs/project_workflow.md](docs/project_workflow.md) for the full diagram.

```text
FastF1 (2025) → load_fastf1_data → build_all_tracks_dataset ┐
OpenF1 (2023, 2024, 2026) → load_openf1_data ─────────────────────┴→ build_features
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
│   └── processed/{2023,2024,2025,2026}/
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
│   ├── data/                       # load_fastf1_data, load_openf1_data, build_all_tracks_dataset
│   ├── features/                   # build_features, race_gaps
│   ├── models/                     # train, explain, compare_seasons, check_new_season, compare_race_gaps, compare_alert_rules, compare_weather, evaluate_thresholds, compare_calibration, benchmark_calibration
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
past-only pit history, track-status flags, gaps between cars, rivals' stops). It also joins weather onto each lap
for the experiment below; the deployed model does not use those columns. See
[docs/modeling_notes.md](docs/modeling_notes.md) for the full feature list and
the columns explicitly excluded to prevent leakage.

## Modeling approach & race-aware validation

Baselines: **Logistic Regression**, **Random Forest**, **Gradient Boosting**.

**Validation is race-aware:** we use `GroupShuffleSplit` on `race_name`, holding
*entire circuits* out of training in every season. We deliberately avoid plain random row splitting,
which leaks within-race correlations and inflates scores. Headline numbers are
reported on held-out races only.

### Results

The deployed model is **gradient boosting trained on 53 races from 2023, 2024 and 2025**. Six circuits (Abu Dhabi,
Emilia Romagna, Great Britain, Italy, Monaco and Qatar) are held out of training in every season, and the whole 2026
season is used for testing only. Rules and pass marks were written down before each test.

| Model on the 23 races of 2026 | Brier | Log loss | ROC-AUC | Alert on this share of laps | Alerts followed by a stop |
|---|---|---|---|---|---|
| **Deployed:** 3 seasons, race gaps, alert at 12.5% | **0.0755** | **0.2662** | **0.772** | **24%** | **22.3%** |
| Before: 3 seasons, no race gaps, alert at 8.6% | 0.0775 | 0.2730 | 0.755 | 35% | 18.7% |
| Older: logistic regression, 2025 only, alert at 7.7% | 0.0802 | 0.2885 | 0.699 | 39% | 15.1% |
| Always guessing the average rate | 0.0835 | 0.3072 | 0.500 | n/a | n/a |

How it got here, with the rules and full results of each step:

1. [Three seasons and gradient boosting](docs/superpowers/plans/2026-12-31-more-seasons.md) instead of logistic
   regression on 2025 only.
2. [A test on 2026](docs/superpowers/plans/2026-12-31-test-on-2026.md), a season that model had never seen.
3. [Race gaps, rivals' stops and a stricter alert line](docs/superpowers/plans/2026-12-31-race-gaps-and-alerts.md).

On the 17 held-out races from 2023 to 2025 the deployed model has Brier 0.0703, ROC-AUC 0.776 and F1 0.30.

- **It beats always guessing the average rate in 20 of the 23 races of 2026.** The gain holds up when the races are
  resampled (Brier difference -0.0082, 95% range -0.0118 to -0.0042). It loses in Canada, Italy and Monaco.
- **Monaco is the weak spot.** The model loses to the average rate there in all four seasons.
- **Most alerts are still false alarms.** On 2026 they fire on 24% of laps, and a stop follows 22% of those. They warn of
  64% of the stops, against 75% with the older, looser alert line.
- **High scores run too high.** On the 17 held-out races from 2023 to 2025, scores above 30% (5% of laps) average 40%, and
  a stop followed 34% of the time. Over the last five laps the average is 2.4% and the observed rate is 0.9%.
- **2026 has been used three times:** once to test the model before this one, once for race gaps and once for the alert
  line. The marks were set each time before scoring, but another change needs races not used so far.

The target is imbalanced: a stop follows about 8% of laps within three laps. Accuracy is therefore misleading, and
these are honest, modest results, not a solved problem.

### Earlier baselines (2025 only)

Three baselines trained on 18 races from 2025 and scored on the six 2025 held-out races, with alerts at 0.5
(`outputs/reports/global_model_metrics.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.76 | 0.20 | 0.63 | 0.31 | 0.75 |
| Random Forest | 0.90 | 0.21 | 0.06 | 0.09 | 0.71 |
| Gradient Boosting | 0.90 | 0.19 | 0.05 | 0.08 | 0.76 |

Logistic regression had the best F1, so it was calibrated and deployed until the three-season model replaced it.

### Weather did not clearly help

Each lap gets the latest reading from its own race at or before the lap start:
air temperature, track temperature, humidity, rainfall and wind speed. All
26,689 laps found a reading, so no lap was missing a start time or started
before the first reading (`outputs/reports/weather_join_summary.csv`).

This experiment used 2025 only. Same split, with and without weather:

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
default threshold, and it was not the deployed model. Nothing was tuned for either
version.

### Calibration and the alert rule

The deployed model's scores are rescaled with sigmoid (Platt) scaling, fitted on scores for circuits the model had not
seen. The held-out circuits take no part in the fit. The app raises an alert when a lap's score is at or above
12.5%. The training pit rate is 8.6% and a calibrated score rarely passes 0.5, so the alert means "clearly more likely
than usual", not "a stop is likely". The line was picked on the training races: the strictest one that still warns of two
thirds of the stops.

Calibration was first added to the 2025-only logistic model, whose raw scores averaged 36.1% when a stop followed 8.7%
of laps. That work, and the richer boosted trees that were tried and rejected on 18 races, is described in
[modeling notes](docs/modeling_notes.md).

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
safety car. It now covers red flags too, which removed about 25 false stops from 2023 and
2024 and changed nothing in 2025. Five false stops remain in Australia 2025 (ALB, STR and LAW, laps 2 to 4).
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

Permutation importance ranks `lap_percentage` (how far into the race) highest, then `stops_vs_field` (own stops against
the rivals' average), `compound_HARD`, `is_pit_lap` and `field_pitted_share`. Safety-car/VSC flags contribute weakly for this target. The permutation scores were computed on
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
python src/data/load_openf1_data.py --year 2023       # and again with --year 2024 and 2026

# Feature engineering + training
python src/features/build_features.py --year 2025 --target-window 3   # and for 2023, 2024 and 2026
python src/models/train_global_model.py               # uses all three seasons

# Analysis + explainability
python src/analysis/track_comparison.py --year 2025
python src/models/explain_model.py
python src/models/compare_weather.py --year 2025       # takes several minutes
python src/models/evaluate_thresholds.py
python src/models/compare_seasons.py
python src/models/check_new_season.py --year 2026
python src/models/compare_race_gaps.py
python src/models/compare_alert_rules.py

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

The dashboard is live at <https://f1-pit-strategy-ml.streamlit.app/>. To deploy your own copy, point a new app at
`app/streamlit_app.py` and choose Python 3.12. The root `requirements.txt` and
the committed data, model and reports are all it needs.

## Limitations

Summarized in [docs/limitations.md](docs/limitations.md). Highlights: modest
predictive performance, an imbalanced target, scores that run high at the top and
on late laps, pit detection dependent on FastF1 and OpenF1 timing, and weak results at Monaco. **Not** strategy software.

## Future improvements

- High-score calibration and alert quality, checked on races not used so far.
- Per-track or track-group models, and a pit-window recommendation layer.
- Richer dashboard prediction views.

## Tools

Python · FastF1 · OpenF1 · pandas · NumPy · scikit-learn · SHAP · Matplotlib ·
Plotly · Streamlit · joblib · pytest
