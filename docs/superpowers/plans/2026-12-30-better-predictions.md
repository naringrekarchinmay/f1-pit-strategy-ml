# Better pit predictions

Rules written before any new feature or model was tried.

## Problem

The calibrated model is honest but weak. On prediction error it only ties with always guessing the average
pit rate, and its ROC-AUC is 0.697 on the six held-out races.

## Assumptions

- "Really good predictions" has no agreed number. This loop aims for the best result the data supports, and says so
  if that is still modest.
- The target, the 18/6 race split and the rows stay the same, so old and new results can be compared.
- A prediction for lap L may use lap L for that driver, but only laps up to L-1 for other drivers. Another car's
  lap L can finish after this driver's does.
- The race distance is known before the start. Weather uses the latest past reading, as already joined.

## The loop

Each round tries one idea, or one small group of related ideas, on the 18 training races only. Every race is
scored by a model that never saw it, and calibration is fitted inside the other races.

- **Main measure:** log loss per race. It rewards both good ranking and honest chances.
- **Keep an idea if** the mean per-race log loss falls, and at least 12 of the 18 races improve.
- **Prefer simple:** between two ideas that pass, a gain under 0.001 is a tie, and the simpler one wins.
- **Stop when** three rounds in a row are rejected, or after 12 rounds.

Trying many ideas on the same 18 races flatters the winner a little. That is why the last check matters.

## Last check, once

The winner is fitted on all 18 training races and scored once on the six held-out races. Nothing is changed
afterwards, whatever the result.

It replaces the calibrated model only if all of these hold:

1. Log loss and Brier score are both lower than the calibrated model's.
2. Brier score is lower than always guessing the training pit rate, in at least 4 of the 6 races.
3. ROC-AUC is higher than 0.697.
4. The average score is within 2 percentage points of the observed rate.

If any fail, the calibrated model stays and the failure is reported.

## Amendment, 2026-12-30, before any held-out race was scored

Rounds 1 to 7 showed a suspicious jump from the pit-lap flag, so the recorded stops were audited. In Canada
(laps 66 to 69) and Australia (laps 2 to 4) the field followed the safety car through the pit lane, several laps in
a row, on the same tyres. Another 21 records are cars entering the pits on their last lap.

A pit lane visit no longer counts as a stop when it happened under a safety car and the car came out on the same
tyres, or when it was the car's last lap. The safety car condition matters: a first version without it also dropped
12 real stops in Miami, where the tyre data is wrong. The target, stint and pit history follow from the new rule.
Rounds 1 to 7 are void, and the loop restarts on the corrected data. The calibrated model is refitted on the same
corrected data, so both sides of the last check use the same target. The old and new counts are both reported.

The last check's ROC-AUC mark becomes "higher than the refitted calibrated model's", since 0.697 was measured on
the old target.

## Result

Twelve rounds were run. On the 18 training races, left-out ROC-AUC rose from 0.733 (calibrated logistic) to 0.827
(boosted trees with pace and tyre rule features). Rounds 8 to 12 were rejected. The rule said to stop after three
rejections in a row; rounds 11 and 12 were run anyway and changed nothing.

The last check, scored once on the six held-out races with the corrected target:

| Model | Log loss | Brier | ROC-AUC | Average score (observed 0.087) |
|---|---|---|---|---|
| Constant training rate | 0.2952 | 0.0792 | 0.500 | 0.077 |
| Calibrated logistic | 0.2748 | 0.0777 | 0.748 | 0.069 |
| Boosted trees | 0.2796 | 0.0776 | 0.734 | 0.079 |

The trees missed three of the four marks: log loss is higher, ROC-AUC is lower, and they beat the constant rate in 3
of 6 races, not 4. **The calibrated logistic model stays**, refitted on the corrected data. The gain that held up came
from correcting the stops and refitting on them.

The loop calibrated with six groups of races, and the shipped model leaves out one race at a time. That is why the
shipped model's Brier score is 0.0774 and not the 0.0777 above. The ranking is identical.

One slip: the variant sent to the last check was a leaner tie of the round 7 winner. Measured against round 6 it
improved 10 of 18 races, not the 12 the rule asks for, so the round 7 winner should have gone instead. It was not
scored afterwards, because a second look at the held-out races would break the rule that matters more.

The drop from 0.827 to 0.734 shows that 18 races are too few to tune on. More tuning on this data would not be
trustworthy. More seasons would help most.

## What an independent check added

A fresh agent recomputed the results and found no leak from the held-out races. It also found limits that belong here:

- **The Brier gain is not settled.** Resampling the six races puts the difference from the constant rate between
  -0.0054 and +0.0031. The model wins 5 of 6 races, but loses Monaco by more than it wins any other.
- **Late laps run too high.** Over the last five laps of the held-out races the average score is 6.4% and a stop
  followed 1.0% of the time. Of 113 held-out laps above 30%, 111 are in Monaco.
- **The alert rule costs a little F1.** The refitted model scores 0.309 before calibration, with alerts at 0.5, and 0.290
  with alerts at the training rate.
- **Plain gradient boosting ranks held-out laps better** (ROC-AUC 0.763 against 0.748) in `global_model_metrics.csv`. That
  baseline was not a candidate here, and it was not picked after the fact.
- **Five false stops remain in Australia** (ALB, STR and LAW, laps 2 to 4). The source data reset the tyre age there, so
  the rule cannot see them.

The late-lap problem and the gradient boosting result are the first things to try next, on more seasons of data. They
were found by looking at the held-out races, so these six races can no longer judge a fix for them.

## Progress

- [x] Sonnet carries the calibrated scores through the app
- [x] Improvement loop
- [x] Last check
- [x] Sonnet builds the stop fix into the pipeline and retrains
- [x] Fresh agent tests everything
- [x] Sonnet fixes what the tester found
- [x] Haiku writes README and docs with humanizer
- [x] Final check and handoff notes
