# Model Explainability Summary

This summarizes what drives the global `will_pit_next_3_laps` model. Predictions are **exploratory and educational**, not professional race strategy advice.

## Top features (native importance)
| feature            |   importance | kind            |
|:-------------------|-------------:|:----------------|
| stops_vs_field     |    0.28131   | tree_importance |
| lap_percentage     |    0.135925  | tree_importance |
| recent_stops_share |    0.119791  | tree_importance |
| field_pitted_share |    0.0584836 | tree_importance |
| compound_HARD      |    0.0519488 | tree_importance |
| laps_since_pit     |    0.0489336 | tree_importance |
| tyre_life          |    0.0449789 | tree_importance |
| current_stint_lap  |    0.0371871 | tree_importance |
| round_number       |    0.0321979 | tree_importance |
| total_laps         |    0.0310484 | tree_importance |

## Top features (permutation importance, sample of all laps)
| feature            |   importance |        std |
|:-------------------|-------------:|-----------:|
| lap_percentage     |    0.0822164 | 0.00285885 |
| stops_vs_field     |    0.0381692 | 0.00372422 |
| compound_HARD      |    0.0290678 | 0.00125325 |
| is_pit_lap         |    0.0214819 | 0.00337902 |
| field_pitted_share |    0.0153242 | 0.00332894 |
| recent_stops_share |    0.0135439 | 0.00247142 |
| current_stint_lap  |    0.0132871 | 0.00181569 |
| total_laps         |    0.0114076 | 0.0012182  |
| lap_number         |    0.0113949 | 0.00157647 |
| round_number       |    0.0112414 | 0.00210617 |

## Answers to key questions
- **Which features most influence pit prediction?** Top permutation features: lap_percentage, stops_vs_field, compound_HARD, is_pit_lap, field_pitted_share.
- **Tire age vs track status:** tyre/stint features rank highly; track-status flags contribute less.
- **Do SC/VSC periods matter?** Safety-car/VSC flags are weaker predictors here.
- **Hardest test races (lowest F1):** Monaco 2024, Monaco 2023, Great Britain 2023.
- **Best-predicted test races (highest F1):** Italy 2024, Italy 2023, Qatar 2023.
- **Does Monaco behave differently?** Monaco was held out of training in every season. Its F1 = 0.204 (2023), 0.061 (2024), 0.249 (2025).

## Figures
- `outputs/figures/explainability/global_feature_importance.png`
- `outputs/figures/explainability/permutation_importance.png`
- `outputs/figures/explainability/shap_summary.png`
