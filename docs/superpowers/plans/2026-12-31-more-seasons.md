# More seasons

Rules written before any 2023 or 2024 lap was looked at.

## Question

Do the 2023 and 2024 seasons make the pit predictions better on races the model has never seen?

## Races

The six held-out circuits (Abu Dhabi, Emilia Romagna, Great Britain, Italy, Monaco, Qatar) stay out of training in
every season. That gives three groups:

- **Training:** all other circuits, 2023 to 2025. About 53 races, up from 18.
- **Fresh check:** the held-out circuits in 2023 and 2024. 11 races, since Emilia Romagna was not run in 2023. Nothing
  has been scored on them, so they decide the result.
- **Old check:** the same circuits in 2025. They have been looked at before, so they are reported but do not decide.

The target, features and stop rule stay as they are.

## Data checks first

For each season: every race loaded, no duplicate laps, stops per race in a believable range, and any lap where many
cars "stop" at once explained. A data fix must be made before any model is scored, and written down here.

## Candidates

1. **Current:** the shipped model, trained on 18 races from 2025.
2. **Logistic, three seasons:** the same method on all training races.
3. **Gradient boosting, three seasons:** scikit-learn defaults, with the same kind of sigmoid calibration. It ranked
   held-out laps better last time and was not a candidate then.

Candidates 2 and 3 are compared on the training races only. Each race is scored by a model that saw no race from that
circuit, in any season. The lower mean log loss per race wins. A gain under 0.001 is a tie, and logistic wins ties.

## Final check, once

The winner is scored once on the 11 fresh races. It replaces the current model only if all of these hold:

1. Log loss and Brier score are both lower than the current model's.
2. Brier score is lower than always guessing the training pit rate, in at least 7 of the 11 races.
3. ROC-AUC is higher than the current model's.
4. The average score is within 2 percentage points of the observed rate.

If any fail, the current model stays and the failure is reported. Nothing is tuned afterwards. The last five laps are
reported separately, because scores there are known to run too high.

## Blocked, 2026-12-31: FastF1's source now needs a paid login

No 2023 or 2024 race was loaded. F1's timing archive has returned 401 for every season since October 2026
([FastF1 issue 978](https://github.com/theOehrly/Fast-F1/issues/978)). FastF1 3.9 and later can sign in with an F1 TV
Access account. The 2025 season still rebuilds here only because it is in the local cache, so don't delete
`data/cache/2025`.

OpenF1 is a free alternative that starts in 2023. Three 2025 races compared with the data already in this project:

| Race | Laps in both | Lap times equal | Compound equal | Tyre age equal | Pit entries, ours / OpenF1 / shared |
|---|---|---|---|---|---|
| Bahrain | 1128 of 1128 | 98.2% | 100% | 100% | 43 / 42 / 42 |
| Canada | 1349 of 1349 | 98.5% | 97.9% | 40.3% (97.3% within one lap) | 83 / 82 / 82 |
| Hungary | 1368 of 1368 | 98.5% | 100% | 100% | 30 / 29 / 29 |

Still to build and check: track status per lap (from race control messages) and position per lap (from timed position
changes). OpenF1 data is CC BY-NC-SA 4.0: non-commercial use, with credit, shared under the same licence.

## Unblocked, 2026-12-31: OpenF1, chosen by Chinmay

Written before any 2023 or 2024 race was converted or scored.

- `src/data/load_openf1_data.py` converts OpenF1 to the project's format. It was checked against 2025 races first.
- OpenF1 sometimes starts a tyre stint one lap early, so stints start on the lap after the recorded pit entry.
- Laps started after the chequered flag are dropped.
- OpenF1 has lost part of some races (44% of the laps in Miami 2025). A race missing more than 5% of its laps is left
  out. If that changes the number of fresh races, mark 2 becomes "at least 64% of them", which is 7 of 11.
- 2025 stays on the FastF1 data.
- In the training comparison each circuit's sigmoid is fitted on the left-out scores of the other circuits.

## Data checks, done before any model was scored

All 46 races loaded (22 in 2023, 24 in 2024), so there are 11 fresh races as planned. No duplicate laps, no race over the
missing-lap limit, and every race distance matches the official one.

- **Cool-down laps:** 16 or so races had one lap too many, because the flag message arrives a second after the winner
  crosses the line. Laps past the race distance in that message are now dropped.
- **Missing pit lists:** at least Bahrain and Monaco 2023 have none. The pit-out flag on the next lap fills the gap.
- **Red flags:** cars sent to the pit lane under a red flag, on unchanged tyres, were counted as stops (about 25). The
  false-stop rule now covers red flags as well as the safety car. 2025 had no red-flag laps, so its data does not change.
- **Many cars at once:** the rest are real tyre changes under a safety car, a red flag or in rain, such as the 101 stops
  at the wet 2023 Dutch race.

## Result

On the 53 training races, each scored by a model that never saw its circuit:

| Candidate | Mean log loss per race | Mean Brier per race | ROC-AUC |
|---|---|---|---|
| Logistic, three seasons | 0.2675 | 0.0742 | 0.749 |
| Gradient boosting, three seasons | 0.2545 | 0.0724 | 0.785 |

Gradient boosting won and was scored once on the 11 fresh races:

| Model | Log loss | Brier | ROC-AUC | Average score (observed 8.2%) | Last five laps (observed 0.9%) |
|---|---|---|---|---|---|
| Constant training rate | 0.2842 | 0.0754 | 0.500 | 8.6% | 8.6% |
| Shipped, 2025 only | 0.2971 | 0.0829 | 0.644 | 8.5% | 8.8% |
| Gradient boosting, three seasons | 0.2581 | 0.0723 | 0.747 | 9.7% | 2.4% |

**All four marks pass.** It beats the constant rate in 9 of 11 races, losing both Monaco races. On the six 2025 races
looked at before, which do not decide, it scores Brier 0.0752 against 0.0774 and ROC-AUC 0.762 against 0.748.

What to be careful about:

- **Monaco 2024 flatters the comparison.** The shipped model did very badly there (Brier 0.114). Without that race the
  gain over the shipped model is 0.0039 Brier, not 0.0106. It still wins 8 of the 11 races.
- **The gain over the constant rate is still not settled.** Resampling the 11 races puts the Brier difference between
  -0.0092 and +0.0038.
- **It runs slightly high** on the fresh races: 9.7% against 8.2%.
- **Both the model type and the amount of data changed.** On the same three seasons, gradient boosting beat logistic on
  the training races, so the new data is not the only cause.

The app keeps showing 2025 only. It read every season folder before, which would have mixed three runnings of the same
race.

## In the app, 2026-12-31: chosen by Chinmay

`train_global_model.py` now trains this model and saves it. The saved file gives the same log loss, Brier score, ROC-AUC
and average score as the final check above, on both groups of races. The alert is still the training pit rate, now 8.6%.

Found after the decision, and not used to change anything: alerts on the six 2025 races are slightly worse than before
(F1 0.277 against 0.290), and better on the fresh races (0.251 against 0.204).
