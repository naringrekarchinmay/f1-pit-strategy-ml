# Limitations

This project is an **exploratory, educational** analysis of Formula 1 pit
strategy. It is **not** professional race-strategy software, and its predictions
should not be used to make real strategic decisions.

## Modeling limitations

- **Modest predictive performance.** The deployed model (calibrated logistic
  regression) reaches ROC-AUC 0.75 and F1 0.29 for `will_pit_next_3_laps` on
  **held-out races**, with the alert at the training pit rate. Recall is 0.67
  and precision is 0.19, so the alert flags many laps that no stop follows. This
  is honest baseline behaviour, not a solved problem.
- **Class imbalance.** About 7.9% of driver-laps are positive (a pit within the
  next 3 laps). Accuracy is therefore a misleading metric; we report precision,
  recall, F1 and ROC-AUC alongside it.
- **Scores run high in some places.** On the six held-out races the average
  score is 6.9% and the observed stop rate is 8.7%. Above 30% the scores run too
  high. In the 34%, 44% and 55% bins of `outputs/reports/calibration_curve.csv`,
  the observed rate is 10.5%, 7.1% and 4.8%. The top bin (62.6%) has only 7
  laps, and its observed rate is 71%.
- **Late laps run too high.** Over the last five laps of the held-out races the
  average score is 6.4% and a stop followed 1.0% of the time. Of the 113
  held-out laps scored above 30%, 111 are in Monaco.
- **The Brier gain over the constant rate is not settled.** The deployed model
  scores 0.077 against 0.079 for always predicting the training pit rate. Resampling
  the six held-out races puts the difference between -0.0054 and +0.0031. The model
  wins 5 of 6 races and loses Monaco.
- **The alert rule costs some F1.** The uncalibrated model scores F1 0.31 with
  alerts at 0.5. The deployed model scores 0.29 with alerts at the training pit rate.
- **A simple gradient boosting model ranks slightly better.** On the same
  held-out races it has ROC-AUC 0.76, against 0.75 for the deployed model. It was
  not a candidate in the calibration work and is not used.
- **A more complex model was rejected.** Boosted trees with pace and tyre rule
  features did better on the training races (left-out ROC-AUC 0.827 against
  0.733) and worse on the held-out races (0.734 against 0.748). Eighteen races
  are too few to tune on.
- **Small held-out set.** The deployed model is evaluated on 6 races, and its
  race-level F1 varies from 0.17 (Monaco) to 0.48 (Abu Dhabi).
- **Race-aware validation lowers scores on purpose.** We hold entire races out
  of training (GroupShuffleSplit on `race_name`). Random row splitting would
  produce higher but misleading numbers because laps from the same race are
  highly correlated.

## Data limitations

- **Event-name resolution.** FastF1 display-name matching is ambiguous (it once
  mapped "Great Britain" to the Austrian GP). Races are now resolved to an exact
  calendar round, but new seasons may need the alias table updated.
- **Weather is not used by the model.** It is joined onto each lap, but it did
  not clearly improve logistic regression across 24 held-out races. It is also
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
  the safety-car condition. A first version without it dropped 12 real Miami
  stops.
- **Pit detection depends on FastF1 timing.** Pit-in/out are inferred from
  FastF1 fields, which occasionally miss laps or mark laps inaccurate.
- **Single season.** Only 2025 is included; there is no cross-season validation.

## Scope

- No claim of strategic optimality, causal inference, or real-time readiness.
- Track groupings (street / high-degradation / fast / mixed) are **analysis
  labels only** and are not used by the pipeline or model.
