# Limitations

This project is an **exploratory, educational** analysis of Formula 1 pit
strategy. It is **not** professional race-strategy software, and its predictions
should not be used to make real strategic decisions.

## Modeling limitations

- **Modest predictive performance.** The best baseline (logistic regression)
  reaches ROC-AUC ≈ 0.70 and F1 ≈ 0.24 for `will_pit_next_3_laps` on **held-out
  races**. Recall is moderate while precision is low — the model flags many pit
  windows it is unsure about. This is honest baseline behaviour, not a solved
  problem.
- **Class imbalance.** Only ~8.5% of driver-laps are positive (a pit within the
  next 3 laps). Accuracy is therefore a misleading metric; we report precision,
  recall, F1 and ROC-AUC alongside it.
- **Probabilities are not calibrated.** The held-out Brier score is 0.190,
  worse than the 0.081 from always predicting the training pit rate. Balanced
  class weights inflate the probabilities. Use them only to rank laps.
- **No better threshold was found.** The threshold chosen on training races
  lowered held-out F1 from 0.242 to 0.201.
- **Small held-out set.** The deployed model is evaluated on 6 races, and its F1
  varies from 0.104 to 0.463 between them.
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
- **Some features assume hindsight or a finished lap.** `total_laps` comes from
  the laps actually run, and `is_pit_lap` describes the current lap.
- **Pit detection depends on FastF1 timing.** Pit-in/out are inferred from
  FastF1 fields, which occasionally miss laps or mark laps inaccurate.
- **Single season.** Only 2025 is included; there is no cross-season validation.

## Scope

- No claim of strategic optimality, causal inference, or real-time readiness.
- Track groupings (street / high-degradation / fast / mixed) are **analysis
  labels only** and are not used by the pipeline or model.
