# Model Explainability Summary

This summarizes what drives the global `will_pit_next_3_laps` model. Predictions are **exploratory and educational**, not professional race strategy advice.

## Top features (native importance)
| feature           |   importance | kind            |
|:------------------|-------------:|:----------------|
| lap_percentage    |    0.315323  | tree_importance |
| has_pitted        |    0.0973682 | tree_importance |
| round_number      |    0.0773989 | tree_importance |
| tyre_life         |    0.0767688 | tree_importance |
| current_stint_lap |    0.059807  | tree_importance |
| is_pit_lap        |    0.0597119 | tree_importance |
| compound_HARD     |    0.0568071 | tree_importance |
| laps_since_pit    |    0.0428346 | tree_importance |
| total_laps        |    0.0365522 | tree_importance |
| lap_number        |    0.0275424 | tree_importance |

## Top features (permutation importance, sample of all laps)
| feature           |   importance |         std |
|:------------------|-------------:|------------:|
| lap_percentage    |    0.109939  | 0.00969052  |
| is_pit_lap        |    0.0407215 | 0.00589335  |
| compound_HARD     |    0.033339  | 0.00167076  |
| round_number      |    0.0268642 | 0.00321288  |
| has_pitted        |    0.0191989 | 0.00455908  |
| current_stint_lap |    0.0173498 | 0.00279552  |
| tyre_life         |    0.0137561 | 0.00251216  |
| total_laps        |    0.0123058 | 0.00103994  |
| lap_number        |    0.0118855 | 0.00114419  |
| compound_SOFT     |    0.0105365 | 0.000901729 |

## Answers to key questions
- **Which features most influence pit prediction?** Top permutation features: lap_percentage, is_pit_lap, compound_HARD, round_number, has_pitted.
- **Tire age vs track status:** tyre/stint features rank highly; track-status flags contribute less.
- **Do SC/VSC periods matter?** Safety-car/VSC flags are weaker predictors here.
- **Hardest test races (lowest F1):** Monaco 2024, Monaco 2023, Monaco 2025.
- **Best-predicted test races (highest F1):** Emilia Romagna 2025, Qatar 2023, Abu Dhabi 2023.
- **Does Monaco behave differently?** Monaco was held out of training in every season. Its F1 = 0.175 (2023), 0.037 (2024), 0.177 (2025).

## Figures
- `outputs/figures/explainability/global_feature_importance.png`
- `outputs/figures/explainability/permutation_importance.png`
- `outputs/figures/explainability/shap_summary.png`
