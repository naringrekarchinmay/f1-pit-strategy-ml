"""Compare ways to make the pit score readable as a chance.

Uses the 18 training races only, leaving one race out at a time. Anything a
method fits sees only the other races. The choice rule was fixed before the first
run, in ``docs/superpowers/plans/2026-12-30-calibrated-scores.md``.

The deployed model is sigmoid, whatever this run picks; that plan says why.

CLI::

    python src/models/compare_calibration.py --year 2025
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.race_gaps import RACE_GAP_COLUMNS  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    load_model_ready,
    race_aware_split,
    select_features,
)

METHODS = ["unweighted", "prior_shift", "sigmoid", "isotonic"]  # simplest first
TIE = 0.0005


def _model(class_weight=None):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=class_weight))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def shift_to_rate(p, rate: float):
    """Undo balanced class weights, which act as if the positive rate were one half."""
    odds = p / (1 - p) * rate / (1 - rate)
    return odds / (1 + odds)


def fold_scores(X_train, y_train, races, X_test) -> dict:
    """Every method's scores for the left-out race."""
    balanced = _model("balanced").fit(X_train, y_train)
    raw = balanced.predict_proba(X_test)[:, 1]
    inner = cross_val_predict(_model("balanced"), X_train, y_train, groups=races,
                              cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
    platt = LogisticRegression(C=1e6).fit(_logit(inner).reshape(-1, 1), y_train)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(inner, y_train)
    rate = y_train.mean()
    return {
        "constant_rate": np.full(len(X_test), rate),
        "balanced": raw,
        "unweighted": _model().fit(X_train, y_train).predict_proba(X_test)[:, 1],
        "prior_shift": shift_to_rate(raw, rate),
        "sigmoid": platt.predict_proba(_logit(raw).reshape(-1, 1))[:, 1],
        "isotonic": isotonic.predict(raw),
    }


def choose(brier: pd.Series) -> str:
    """The simplest method within ``TIE`` of the lowest Brier score."""
    return next(m for m in METHODS if brier[m] <= brier[METHODS].min() + TIE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare calibration methods on training races.")
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    df = load_model_ready(PROCESSED_DIR / str(args.year) / "model_ready_all_tracks.csv")
    X, y, _ = select_features(df.drop(columns=RACE_GAP_COLUMNS))  # added after this comparison
    train, _ = race_aware_split(X, y, df["race_name"])
    X, y, races = X.iloc[train], y.iloc[train], df["race_name"].iloc[train]

    scores = pd.DataFrame(index=X.index, columns=["constant_rate", "balanced", *METHODS], dtype=float)
    for fit, out in LeaveOneGroupOut().split(X, y, races):
        for method, p in fold_scores(X.iloc[fit], y.iloc[fit], races.iloc[fit], X.iloc[out]).items():
            scores.iloc[out, scores.columns.get_loc(method)] = p

    result = pd.DataFrame([
        {"method": m, "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p.clip(1e-6, 1 - 1e-6)),
         "roc_auc": roc_auc_score(y, p), "mean_predicted": p.mean(), "observed_rate": y.mean(),
         "max_predicted": p.max()}
        for m, p in scores.items()
    ])
    chosen = choose(result.set_index("method")["brier"])
    result["chosen"] = result["method"] == chosen
    result.to_csv(REPORTS_DIR / "calibration_comparison.csv", index=False)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
