# Limitations

This project is an **exploratory, educational** analysis of Formula 1 pit
strategy. It is **not** professional race-strategy software, and its predictions
should not be used to make real strategic decisions.

## Modeling limitations

- **Modest predictive performance.** On the 23 races of 2026, which it never trained on, the deployed model (calibrated
  gradient boosting) reaches ROC-AUC 0.77 and Brier 0.0755 for `will_pit_next_3_laps`, against 0.0835 for always guessing
  the average rate.
- **Class imbalance.** About 8% of driver-laps are positive (a pit within the next 3 laps). Accuracy is therefore a
  misleading metric; we report precision, recall, F1 and ROC-AUC alongside it.
- **It beats always guessing the average rate in 20 of the 23 races of 2026.** The gain holds up when the races are
  resampled (Brier difference -0.0082, 95% range -0.0118 to -0.0042). It loses in Canada, Italy and Monaco.
- **Monaco is the weak spot.** The model loses to the average rate there in all four seasons.
- **Most alerts are still false alarms.** On 2026 they fire on 24% of laps, and a stop follows 22% of those. They warn of
  64% of the stops, against 75% with the older, looser alert line.
- **High scores run too high.** On the 17 held-out races from 2023 to 2025, scores above 30% (5% of laps) average 40%, and
  a stop followed 34% of the time. Over the last five laps the average is 2.4% and the observed rate is 0.9%.
- **2026 has been used three times:** once to test the model before this one, once for race gaps and once for the alert
  line. The marks were set each time before scoring, but another change needs races not used so far.
- **Weaker at unknown circuits.** Before race gaps were added, the 2026 Brier gain over the average rate was 0.0027 at 7
  circuits the model was not trained on and 0.0074 at 16 it knows. This was not measured again.
- **A rival's stop is confirmed with a little hindsight.** Whether a pit lane visit counts as a stop depends on that
  car's next lap, so the rival-stop features inherit it. Nothing else in them looks ahead.
- **Few held-out circuits.** The 17 held-out races from 2023 to 2025 come from only 6 circuits. Race-level F1 is lowest
  at Monaco (0.06 in 2024).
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
