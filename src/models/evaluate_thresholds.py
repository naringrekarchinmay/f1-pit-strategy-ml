"""Threshold choice and calibration for the deployed (saved) model.

The threshold is chosen from out-of-fold predictions on the training races only
(leave-one-race-out within them, calibrating inside each fold). The saved model
is then scored on the held-out races at that threshold and at its alert
threshold. The model itself is not changed.

CLI::

    python src/models/evaluate_thresholds.py --year 2025
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import plotting as pal  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    FIGURES_DIR,
    MODEL_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    calibrate_logistic,
    load_model_ready,
    select_features,
)
from src.plotting import apply_dark_theme  # noqa: E402

THRESHOLDS = np.round(np.arange(1, 100) / 100, 2)


def _scores(y, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def sweep_thresholds(y, proba) -> pd.DataFrame:
    return pd.DataFrame([{"threshold": t, **_scores(y, proba, t)} for t in THRESHOLDS])


def best_threshold(sweep: pd.DataFrame) -> float:
    """Threshold with the highest F1 (the lowest such threshold on ties)."""
    return float(sweep.loc[sweep["f1"].idxmax(), "threshold"])


def by_race(y, proba, races, threshold: float, label: str) -> pd.DataFrame:
    """Per-race scores at ``threshold`` plus a pooled row over all given races."""
    frame = pd.DataFrame({"race_name": np.asarray(races), "y": np.asarray(y), "p": proba})
    groups = [*frame.groupby("race_name"), ("All held-out races", frame)]
    return pd.DataFrame(
        [
            {"threshold_choice": label, "threshold": threshold, "race_name": race,
             "n_laps": len(g), "n_positives": int(g["y"].sum()),
             **_scores(g["y"], g["p"], threshold)}
            for race, g in groups
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold and calibration analysis.")
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    df = load_model_ready(PROCESSED_DIR / str(args.year) / "model_ready_all_tracks.csv")
    X, y, names = select_features(df)
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    if names != meta["features"]:
        raise SystemExit("Dataset features do not match the saved model.")
    model = joblib.load(MODEL_DIR / "pit_strategy_model.pkl")

    races = df["race_name"]
    test = races.isin(meta["test_races"]).to_numpy()
    train = ~test

    X_train, y_train, train_races = X[train], y[train], races[train]
    oof = np.empty(len(X_train))
    for fit, out in LeaveOneGroupOut().split(X_train, y_train, train_races):
        fold = clone(model).fit(X_train.iloc[fit], y_train.iloc[fit])
        calibrate_logistic(fold, X_train.iloc[fit], y_train.iloc[fit], train_races.iloc[fit])
        oof[out] = fold.predict_proba(X_train.iloc[out])[:, 1]
    sweep = sweep_thresholds(y[train], oof)
    chosen = best_threshold(sweep)
    sweep.to_csv(REPORTS_DIR / "threshold_sweep_training_oof.csv", index=False)

    proba = model.predict_proba(X[test])[:, 1]
    held_out = pd.concat(
        [
            by_race(y[test], proba, races[test], meta["alert_threshold"], "alert"),
            by_race(y[test], proba, races[test], chosen, "chosen_on_training_races"),
        ],
        ignore_index=True,
    )
    held_out.to_csv(REPORTS_DIR / "threshold_test_by_race.csv", index=False)

    observed, predicted = calibration_curve(y[test], proba, n_bins=10)
    counts = np.histogram(proba, bins=np.linspace(0, 1, 11))[0]
    curve = pd.DataFrame(
        {"mean_predicted": predicted, "observed_rate": observed, "n_laps": counts[counts > 0]}
    )
    curve.to_csv(REPORTS_DIR / "calibration_curve.csv", index=False)

    base_rate = float(y[train].mean())
    calibration = pd.DataFrame(
        [{
            "chosen_threshold": chosen,
            "brier": brier_score_loss(y[test], proba),
            "brier_constant_training_rate": brier_score_loss(y[test], np.full(test.sum(), base_rate)),
            "mean_predicted_probability": proba.mean(),
            "observed_positive_rate": y[test].mean(),
            "training_positive_rate": base_rate,
            "n_train_races": races[train].nunique(),
            "n_test_races": races[test].nunique(),
        }]
    )
    calibration.to_csv(REPORTS_DIR / "calibration_summary.csv", index=False)

    apply_dark_theme()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color=pal.MUTED, label="Perfect calibration")
    ax.plot(curve["mean_predicted"], curve["observed_rate"], marker="o",
            color=pal.ACCENT, label="Saved model")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed pit rate")
    ax.set_title("Calibration (held-out races)"); ax.legend()
    fig.savefig(FIGURES_DIR / "calibration_curve_global.png"); plt.close(fig)

    print(calibration.T.to_string())
    print(curve.to_string(index=False))
    print(held_out.drop(columns=["n_laps"]).to_string(index=False))


if __name__ == "__main__":
    main()
