# Track Comparison Summary (2025)

- Races analyzed: **24**
- Total laps: **26,689**
- Drivers: **21**

> Track groupings are analysis labels only and are not used by the data pipeline or model.

## Average pit stops per driver (top 5)
| race_name     |   avg_pit_stops |
|:--------------|----------------:|
| Spain         |         2.84211 |
| Australia     |         2.4375  |
| Qatar         |         2.15789 |
| Bahrain       |         2.1     |
| Great Britain |         2.05882 |

## Average stint length by race (top 5 longest)
| race_name     |   avg_stint_length |
|:--------------|-------------------:|
| Singapore     |            28.5814 |
| Hungary       |            27.9184 |
| Mexico City   |            26.8723 |
| Miami         |            26.4474 |
| United States |            26.0244 |

## Pit stops under safety car / VSC (top 5 share)
| race_name      |   pit_under_sc_vsc_share |
|:---------------|-------------------------:|
| Australia      |                 0.717949 |
| Emilia Romagna |                 0.648649 |
| Netherlands    |                 0.615385 |
| Miami          |                 0.444444 |
| Qatar          |                 0.439024 |

## Track groupings (analysis labels)
- **street**: Monaco, Singapore, Azerbaijan, Las Vegas, Saudi Arabia
- **high_degradation**: Bahrain, Spain, Hungary, Qatar
- **fast_flowing**: Great Britain, Belgium, Italy, Japan
- **mixed**: Canada, Austria, Mexico City, São Paulo, Abu Dhabi

## Race-level model performance (held-out test races)
Model performance is reported only for races held out of training (race-aware split), so coverage is a subset of all races.

| model               | race_name      |   n_laps |   n_positives |   accuracy |   precision |   recall |       f1 |
|:--------------------|:---------------|---------:|--------------:|-----------:|------------:|---------:|---------:|
| logistic_regression | Abu Dhabi      |     1156 |            81 |   0.898789 |   0.375     | 0.666667 | 0.48     |
| logistic_regression | Great Britain  |      825 |           103 |   0.741818 |   0.29927   | 0.796117 | 0.435013 |
| logistic_regression | Qatar          |     1067 |           121 |   0.848172 |   0.364238  | 0.454545 | 0.404412 |
| logistic_regression | Emilia Romagna |     1207 |           107 |   0.727423 |   0.191667  | 0.64486  | 0.295503 |
| logistic_regression | Italy          |      974 |            57 |   0.577002 |   0.121535  | 1        | 0.21673  |
| logistic_regression | Monaco         |     1425 |           107 |   0.545965 |   0.0994065 | 0.626168 | 0.171575 |

## Figures
- `outputs/figures/track_comparison/pit_stop_count_by_race.png`
- `outputs/figures/track_comparison/avg_stint_length_by_race.png`
- `outputs/figures/track_comparison/compound_usage_by_race.png`
- `outputs/figures/track_comparison/pit_lap_distribution_by_race.png`
- `outputs/figures/track_comparison/race_level_model_performance.png`
