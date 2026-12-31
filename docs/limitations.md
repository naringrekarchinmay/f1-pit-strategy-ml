# Limitations

This project is an **exploratory, educational** analysis of Formula 1 pit
strategy. It is **not** professional race-strategy software, and its predictions
should not be used to make real strategic decisions.

## Modeling limitations

- **Modest predictive performance.** The deployed model (calibrated gradient boosting, trained on 53 races from 2023 to
  2025) reaches ROC-AUC 0.75 and F1 0.26 for `will_pit_next_3_laps` on 17 **held-out races**, with the alert at the
  training pit rate. Recall is 0.69 and precision is 0.16.
- **Class imbalance.** About 8% of driver-laps are positive (a pit within the next 3 laps). Accuracy is therefore a
  misleading metric; we report precision, recall, F1 and ROC-AUC alongside it.
- **Monaco is the weak spot.** The deployed model beats always guessing the training pit rate in 13 of the 17 held-out
  races. It loses all three Monaco races and Italy 2025.
- **The gain over the constant rate was not settled until 2026.** Resampling the 11 fresh races puts the Brier difference between
  -0.0092 and +0.0038. On the 23 races of 2026 it is between -0.0090 and -0.0027.
- **Monaco 2024 flatters the gain over the old model.** Without that race the Brier gain is 0.0039, not 0.0106.
- **Alerts are no better on 2025.** On the six 2025 races F1 is 0.277, against 0.290 before. Over all 17 held-out races
  the alert flags 36% of laps, and a stop follows 16% of those.
- **High scores run too high.** Scores above 30% (6% of held-out laps) average 37%, and a stop followed 27% of the time.
  Over the last five laps the average is 2.4% and the observed rate is 0.9%.
- **It runs slightly high on the fresh races.** The average score is 9.7% and the observed rate is 8.2%.
- **Few held-out circuits.** The 17 held-out races come from only 6 circuits. Race-level F1 varies from 0.04 (Monaco
  2024) to 0.54 (Abu Dhabi 2023).
- **Weaker at unknown circuits.** On 2026 the Brier gain over the constant rate is 0.0027 at 7 circuits it was not
  trained on and 0.0074 at 16 it knows. It loses in Azerbaijan, Canada, Italy and Monaco.
- **The held-out races have now been used.** 2026 has been scored once, without studying its errors, so it can serve one
  more fair check.
- **Race-aware validation lowers scores on purpose.** We hold entire circuits out
  of training (GroupShuffleSplit on `race_name`). Random row splitting would
  produce higher but misleading numbers because laps from the same race are
  highly correlated.

## Data limitations

- **Event-name resolution.** FastF1 display-name matching is ambiguous (it once
  mapped "Great Britain" to the Austrian GP). Races are now resolved to an exact
  calendar round, but new seasons may need the alias table updated.
- **Weather is not used by the model.** It is joined onto each lap, but it did
  not clearly improve logistic regression across 24 held-out races from 2025. It is also
  observed track weather only, with no forecast.
- **Some features use hindsight.** `total_laps` comes from the laps actually run.
  Whether a pit lane visit counts as a stop is decided from the next lap's tyres
  and track status, and a pit-in on a driver's last lap does not count. So
  `is_pit_lap` and the stop history use a little hindsight.
- **Some false stops remain.** The combined dataset drops pit lane visits that
  are not stops (see the README). Five false stops remain in Australia (ALB, STR
  and LAW, laps 2 to 4), because the source data resets tyre age there and the
  rule cannot see them.
- **Miami's tyre data is wrong at the source.** That is why the stop rule keeps
  the safety-car or red-flag condition. A first version without it dropped 12 real Miami
  stops.
- **Pit detection depends on FastF1 timing.** Pit-in/out are inferred from
  FastF1 fields, which occasionally miss laps or mark laps inaccurate.
- **Two data sources.** 2025 comes from FastF1; 2023 and 2024 come from OpenF1. Stop counts and targets matched in 6 of
  8 races loaded from both. OpenF1 is missing 44% of the laps in Miami 2025, so a race missing more than 5% of its laps
  is left out. None was in 2023 or 2024.
- **2025 cannot be downloaded again for free.** FastF1's source has needed a paid F1 TV login since October 2026.
- **OpenF1 data is for non-commercial use** (CC BY-NC-SA 4.0), with credit, shared under the same licence.
- **The app shows 2025 only.** The other seasons are used for training and testing.

## Scope

- No claim of strategic optimality, causal inference, or real-time readiness.
- Track groupings (street / high-degradation / fast / mixed) are **analysis
  labels only** and are not used by the pipeline or model.
