# Calibrated pit scores

Written before any calibration method was run.

## Problem

On the six held-out races the saved model's average score is 36.1%, but a stop follows 8.9% of the time.
Its Brier score is 0.190, worse than 0.081 for always predicting the training pit rate.
The likely cause is `class_weight="balanced"`, which trains as if half of all laps came before a stop.

## Assumptions

- "Recalibrate" means the score should be readable as a chance. It does not mean finding a better model.
- The model stays logistic regression, with the same features and the same 18/6 race split.
- The six held-out races have been reported on before, so they are a check and not fresh evidence.

## Candidates, simplest first

1. `unweighted`: the same model without class weights.
2. `prior_shift`: the saved model's odds, scaled back to the training pit rate.
3. `sigmoid`: the saved model with Platt scaling.
4. `isotonic`: the saved model with isotonic scaling.

The current model (`balanced`) and a constant training rate are the references.

## Choice rule

Score each candidate on the 18 training races only, leaving one race out at a time. Anything a candidate
fits (weights, rate, calibrator) sees only the other races. Take the lowest pooled Brier score. If a simpler
candidate is within 0.0005 of it, take the simpler one.

## Alert rule

The app needs a yes or no alert. A calibrated score rarely passes 0.5, so the alert becomes "more likely than
usual": score at or above the training pit rate. This is fixed here and not tuned.

## Pass marks on the six held-out races

1. Average score within 2 percentage points of the observed rate.
2. Brier score below the constant training rate's.
3. ROC-AUC no more than 0.01 below the saved model's 0.697.
4. Alert F1 no more than 0.01 below the saved model's 0.242.

If a mark is missed, report it as missed. Do not switch candidates after looking at the held-out races.

## Steps

1. `src/models/compare_calibration.py` applies the choice rule. Check: a report in `outputs/reports/`.
2. Put the winner in `train_global_model.py` and retrain with scikit-learn 1.6.1. Check: the four marks.
3. Update the app, reports, docs and tests. Check: `pytest`, and every page in a browser.

## Results on the original data

Sigmoid was chosen: Brier 0.0732 on left-out training races, within the tie margin of isotonic's 0.0730. All four
pass marks were met on the held-out races, but the Brier mark only just (0.08101 against 0.08108 for the constant
rate). Treat that one as a tie.

## Departure from the choice rule, on the corrected data

The recorded stops were then corrected (see `2026-12-30-better-predictions.md`) and the comparison was rerun. This
time the rule picks isotonic: Brier 0.0671 against 0.0690 for sigmoid, a gap larger than the tie margin.

Sigmoid was kept anyway, against the rule. The reasons use training races only:

- Isotonic has the lower Brier score in 11 of 18 races, which is close to a coin toss. Log loss is level (0.2537 and
  0.2535).
- It ranks laps worse (ROC-AUC 0.714 against 0.734), because it gives many laps the same score.
- Its highest score is 1.0. The app would tell people a stop is certain.

The sigmoid model had already been scored on the held-out races when this came up. Isotonic was not scored on them,
so its held-out result is unknown. `calibration_comparison.csv` still marks isotonic as the rule's choice.
