# Project Workflow

End-to-end flow from raw data to the dashboard. 2025 comes from FastF1. 2023, 2024 and 2026 come from OpenF1:
`src/data/load_openf1_data.py` writes the same per-race and combined files, and joins the flow at `build_features.py`.

```text
FastF1 API
   │  (per race, resolved to exact calendar round)
   ▼
src/data/load_fastf1_data.py ──► data/processed/<year>/<race>/race_laps.csv
   │                                                         weather.csv
   ▼
src/data/build_all_tracks_dataset.py ──► data/processed/2025/laps_all_tracks.csv
   │                                       outputs/reports/all_tracks_build_summary.csv
   ▼
src/features/build_features.py ──► data/processed/2025/model_ready_all_tracks.csv
   │                                 outputs/reports/feature_engineering_summary.csv
   ▼
src/models/train_global_model.py ──► models/global/pit_strategy_model.pkl   (all three seasons)
   │                                   models/global/model_metadata.json
   │                                   outputs/reports/race_level_model_metrics.csv
   │                                   outputs/reports/deployed_model_metrics.csv
   │                                   outputs/figures/confusion_matrix_global.png
   ├──► src/models/evaluate_thresholds.py ──► outputs/reports/{threshold,calibration}_*.csv
   ├──► src/models/compare_seasons.py ──► outputs/reports/season_*.csv
   ├──► src/models/check_new_season.py ──► outputs/reports/new_season_check_*.csv
   ├──► src/models/compare_race_gaps.py ──► outputs/reports/race_gap_*.csv
   ├──► src/models/compare_alert_rules.py ──► outputs/reports/alert_rules_*.csv
   ├──► src/analysis/track_comparison.py ──► outputs/figures/track_comparison/*
   │                                          outputs/reports/track_comparison_summary.md
   └──► src/models/explain_model.py ──► outputs/figures/explainability/*
                                         outputs/reports/model_explainability_summary.md
   ▼
app/streamlit_app.py (+ app/views/*) ──► interactive multi-track dashboard
```

The combined dataset applies the stop rule described in
[data_dictionary.md](data_dictionary.md). Per-race files keep the source's records.

## Commands

```bash
pip install -r requirements-pipeline.txt

# 1. Build per-race + combined laps (Phase 3–4)
python src/data/load_fastf1_data.py --year 2025 --race Monaco --session R
python src/data/build_all_tracks_dataset.py --year 2025 --session R
python src/data/load_openf1_data.py --year 2023   # and again with --year 2024 and 2026

# 2. Feature engineering (Phase 5)
python src/features/build_features.py --year 2025 --target-window 3   # and for 2023 and 2024

# 3. Train global model with race-aware validation (Phase 6)
python src/models/train_global_model.py

# 4. Analysis & explainability (Phase 7–8)
python src/analysis/track_comparison.py --year 2025
python src/models/explain_model.py
python src/models/compare_weather.py --year 2025
python src/models/evaluate_thresholds.py
python src/models/compare_seasons.py
python src/models/check_new_season.py --year 2026
python src/models/compare_race_gaps.py
python src/models/compare_alert_rules.py

# 5. Dashboard (Phase 9)
streamlit run app/streamlit_app.py

# Tests
pytest
```

## Phase history

- **Phase 1–4:** reusable FastF1 pipeline, multi-track dataset (Monaco → all 2025 races).
- **Phase 5:** leakage-safe feature engineering + `will_pit_next_3_laps` target.
- **Phase 6:** race-aware baseline models (LR / RF / GB).
- **Phase 7:** track comparison analysis.
- **Phase 8:** model explainability (importance, permutation, SHAP).
- **Phase 9:** multi-page Streamlit dashboard.
- **Phase 10–12:** documentation, tests, verification.
- **Later:** calibration on 2025, then gradient boosting trained on 2023 to 2025.
