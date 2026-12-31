# Model Explainability Summary

This summarizes what drives the global `will_pit_next_3_laps` model. Predictions are **exploratory and educational**, not professional race strategy advice.

## Top features (native importance)
| feature             |   importance | kind            |
|:--------------------|-------------:|:----------------|
| lap_percentage      |     1.39643  | abs_coefficient |
| lap_number          |     0.992867 | abs_coefficient |
| laps_since_last_pit |     0.32001  | abs_coefficient |
| laps_since_pit      |     0.32001  | abs_coefficient |
| current_stint_lap   |     0.32001  | abs_coefficient |
| is_pit_lap          |     0.296554 | abs_coefficient |
| tyre_life           |     0.278263 | abs_coefficient |
| total_laps          |     0.232636 | abs_coefficient |
| compound_SOFT       |     0.206655 | abs_coefficient |
| compound_UNKNOWN    |     0.198811 | abs_coefficient |

## Top features (permutation importance, sample of all laps)
| feature             |   importance |        std |
|:--------------------|-------------:|-----------:|
| lap_percentage      |    0.219143  | 0.00563322 |
| lap_number          |    0.128887  | 0.00742205 |
| laps_since_last_pit |    0.0630973 | 0.00465285 |
| laps_since_pit      |    0.0630973 | 0.00465285 |
| current_stint_lap   |    0.0630973 | 0.00465285 |
| total_laps          |    0.0325398 | 0.00406113 |
| is_pit_lap          |    0.0282718 | 0.00534758 |
| tyre_life           |    0.0230569 | 0.00343481 |
| compound_SOFT       |    0.0210927 | 0.00218587 |
| compound_HARD       |    0.0201059 | 0.00462618 |

## Answers to key questions
- **Which features most influence pit prediction?** Top permutation features: lap_percentage, lap_number, laps_since_last_pit, laps_since_pit, current_stint_lap.
- **Tire age vs track status:** tyre/stint features rank highly; track-status flags contribute less.
- **Do SC/VSC periods matter?** Safety-car/VSC flags are weaker predictors here.
- **Hardest test races (lowest F1):** Monaco, Italy, Emilia Romagna.
- **Best-predicted test races (highest F1):** Qatar, Great Britain, Abu Dhabi.
- **Does Monaco behave differently?** Monaco F1 = 0.172 on held-out evaluation (present in the test split).

## Figures
- `outputs/figures/explainability/global_feature_importance.png`
- `outputs/figures/explainability/permutation_importance.png`
- `outputs/figures/explainability/shap_summary.png`
