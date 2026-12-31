# Race gaps, rival stops and fewer false alerts

Rules written before any new feature or alert rule was tried. The only 2026 results seen are the pooled and per-race
scores of the deployed model.

## Step 1: race gaps and rival stops

**Question:** does the model predict better when it knows the gaps between cars and when rivals stop?

A prediction is made when the driver finishes lap L, at time T. Every new feature uses only what had happened by T:

- **Gaps:** `gap_ahead` is the gap to the car one place ahead at the end of lap L. `gap_behind` is the gap to the car one
  place behind at the end of lap L-1, because that car finishes lap L after T. Both are capped at 60 seconds.
- **Rival stops:** a rival's stop counts once the rival has finished the lap it pitted on. `field_pitted_share` (rivals
  that have stopped), `stops_vs_field` (own stops minus the rivals' average), `recent_stops_share` (rivals that stopped
  since this driver began lap L-2) and `neighbour_stopped` (a car one place either side at the end of lap L-3 has stopped
  since then).

Three candidates: gaps, rival stops, and both. Model settings do not change. Each is compared with the deployed model on
the 53 training races, every race scored by a model that never saw its circuit.

**Keep a candidate if** its mean log loss per race is at least 0.001 lower and at least 36 of 53 races improve. Within
0.001 of each other, the one with fewer features wins. No further rounds.

**Final check, once, on 2026.** The winner is trained on the 53 training races and replaces the deployed model only if:

1. Log loss and Brier score are both lower than the deployed model's over all laps.
2. Brier score is lower in at least 14 of the 23 races.
3. ROC-AUC is not lower.
4. The average score is within 2 percentage points of the observed rate.

## Step 2: fewer false alerts

Run after step 1, on whichever model stays. Scores do not change, only the rule for raising an alert.

- **Alert precision:** the share of alert laps with a stop in the next three laps.
- **Stops warned:** the share of real stops with an alert on at least one of the three laps before.

Two kinds of rule are tried on the left-out scores of the 53 training races: a higher threshold, and a threshold that
must be passed two laps running. For each, take the strictest threshold (steps of 0.5 points) that still warns of at
least two thirds of the stops. The kind with the higher precision wins. Within 1 point, the plain threshold wins.

**Final check, once, on 2026.** The new rule is used only if precision is at least 3 points higher than with the current
rule, and it still warns of at least 60% of the stops.

If a step fails, the app stays as it is for that step and the result is written here.

## Details fixed before building

- **Lap end** is the driver's next lap start. On the last recorded lap it is the lap start plus the lap time, or plus the
  race's median lap time if that is missing. Pit entry times are never used, because the two sources record them
  differently.
- **No gap to measure** (the leader, the last car, lap 1 for `gap_behind`) counts as 60 seconds, never 0.
- **Source check first:** the features are built for the 2025 races loaded from both FastF1 and OpenF1, and compared. If
  they disagree badly, step 1 stops, because 2026 comes only from OpenF1.
- **Leak test:** recomputing a row with every lap that ends after T removed must give the same features. One known limit
  remains: whether a rival's visit counts as a stop is still confirmed by that rival's next lap.
- **Stops warned** uses the laps that exist when a stop has fewer than three before it. Stops on lap 1 are left out.
- **2026 is used up after this.** It is scored once for each step, and later ideas need other races.

## Result, step 1: passed

**Source check.** In the eight 2025 races loaded from both sources, `gap_ahead` agrees within a second on 96% to 100% of
laps. The rival-stop features are the same in five. Three races differ:

- **Great Britain:** OpenF1 has 20 cars and FastF1 has 19, so `field_pitted_share` differs by 0.04 on average.
- **Australia:** 40 stops against 39, and `stops_vs_field`, the most used new feature, differs by 0.22 on average.
- **Miami:** far off, because OpenF1 is missing 44% of its laps. The missing-lap rule would leave that race out.

That was judged good enough to go on. Afterwards, the six held-out races from 2025, which are FastF1 data, improved too
(Brier 0.0752 to 0.0735), so the gain is not only on one source.

| Training races (53) | Mean log loss per race | Mean Brier per race | ROC-AUC | Races improved |
|---|---|---|---|---|
| Deployed | 0.2545 | 0.0724 | 0.785 | |
| Gaps | 0.2536 | 0.0721 | 0.787 | 35 |
| Rival stops | 0.2467 | 0.0700 | 0.800 | 38 |
| **Both** | **0.2445** | **0.0694** | **0.804** | **40** |

| 2026 (23 races, scored once) | Log loss | Brier | ROC-AUC | Average score (observed 9.2%) |
|---|---|---|---|---|
| Deployed | 0.2730 | 0.0775 | 0.755 | 9.5% |
| **Both** | **0.2662** | **0.0755** | **0.772** | 9.6% |

Brier is lower in 15 of 23 races, one more than needed. It is worse in Abu Dhabi, Australia, Canada, Italy, Madrid, Mexico
City, São Paulo and the United States. Resampling the races puts the mean difference between -0.0037 and -0.0005. Most of
the gain comes from the rivals' stops, not the gaps.

## Result, step 2: passed

On the training races the plain threshold won at 12.5%. The two-laps rule was less than a point more precise.

| 2026 (868 stops, scored once) | Laps with an alert | Alerts followed by a stop | Stops warned |
|---|---|---|---|
| Training pit rate, 8.6% | 33.5% | 18.8% | 75.0% |
| **12.5%** | **23.7%** | **22.3%** | **64.1%** |

Precision rises by 3.5 points (3 needed), which is about a third fewer false alerts. The price is fewer stops warned.

Both changes are in the app. The saved model reproduces the step 1 scores exactly.
