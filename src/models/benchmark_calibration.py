"""Before and after calibrating the 2025-only logistic model, on the six held-out races.

A record of finished work: it needs the model saved in commit 135e88d.

The old model and its features both come from ``--before-ref``, with alerts at
0.5. It is scored against the stops as then recorded, and again against the
corrected stops. The new model is the saved one with its alert threshold, and
the constant rate always guesses the corrected training pit rate.

CLI::

    python src/models/benchmark_calibration.py --year 2025
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import plotting as pal  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    FIGURES_DIR,
    MODEL_DIR,
    REPORTS_DIR,
    load_model_ready,
    select_features,
)
from src.plotting import apply_dark_theme  # noqa: E402

# main before calibration and the stop fix; main itself moves after the merge.
BEFORE_REF = "92edce63b913958a5c6c0b372fafa441674bfd18"


def metrics(y, proba, threshold: float | None = None) -> dict:
    """Score quality, plus alert quality when there is an alert ``threshold``."""
    row = {
        "mean_score": proba.mean(),
        "observed_rate": y.mean(),
        "gap_points": (proba.mean() - y.mean()) * 100,
        "brier": brier_score_loss(y, proba),
        "log_loss": log_loss(y, proba),
        "roc_auc": roc_auc_score(y, proba),
    }
    if threshold is not None:
        pred = proba >= threshold
        row.update(
            alert_threshold=threshold,
            precision=precision_score(y, pred, zero_division=0),
            recall=recall_score(y, pred, zero_division=0),
            f1=f1_score(y, pred, zero_division=0),
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Before/after benchmark.")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--before-ref", default=BEFORE_REF)
    args = parser.parse_args()

    def at_ref(path: str) -> io.BytesIO:
        return io.BytesIO(subprocess.check_output(["git", "show", f"{args.before_ref}:{path}"], cwd=PROJECT_ROOT))

    data_path = f"data/processed/{args.year}/model_ready_all_tracks.csv"
    df, old_df = load_model_ready(PROJECT_ROOT / data_path), pd.read_csv(at_ref(data_path))
    keys = ["race_name", "driver", "lap_number"]
    if not df[keys].equals(old_df[keys]):
        raise SystemExit("Old and new rows do not line up by race, driver and lap.")
    X, y, names = select_features(df)
    old_X, old_y, old_names = select_features(old_df)
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    if not names == old_names == meta["features"]:
        raise SystemExit("Dataset features do not match the saved model.")

    old = joblib.load(at_ref("models/global/pit_strategy_model.pkl")).predict_proba(old_X)[:, 1]
    new = joblib.load(MODEL_DIR / "pit_strategy_model.pkl").predict_proba(X)[:, 1]
    races = df["race_name"]
    test = races.isin(meta["test_races"]).to_numpy()
    runs = {  # label: (scores, target, alert threshold)
        "old model, old stops": (old, old_y, 0.5),
        "old model, corrected stops": (old, y, 0.5),
        "new model, corrected stops": (new, y, meta["alert_threshold"]),
        "constant rate, corrected stops": (np.full(len(y), y[~test].mean()), y, None),
    }

    pooled = pd.DataFrame([
        {"model": label, **metrics(target[test].to_numpy(), p[test], threshold)}
        for label, (p, target, threshold) in runs.items()
    ])
    columns = dict(zip(runs, ["old_on_old", "old_on_corrected", "new", "constant"]))
    per_race = []
    for race in sorted(meta["test_races"]):
        rows = (races == race).to_numpy()
        brier = {f"brier_{columns[label]}": brier_score_loss(target[rows], p[rows])
                 for label, (p, target, _) in runs.items()}
        per_race.append({"race_name": race, "n_laps": int(rows.sum()), "stop_soon_laps": int(y[rows].sum()),
                         **brier, "new_beats_constant": brier["brier_new"] < brier["brier_constant"]})
    per_race = pd.DataFrame(per_race)
    pooled.to_csv(REPORTS_DIR / "calibration_benchmark.csv", index=False)
    per_race.to_csv(REPORTS_DIR / "calibration_benchmark_by_race.csv", index=False)

    apply_dark_theme()
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color=pal.MUTED, label="Perfect")
    for label, p, color in (("Old model", old, pal.INK), ("New model", new, pal.ACCENT)):
        observed, predicted = calibration_curve(y[test], p[test], n_bins=10)
        ax.plot(predicted, observed, marker="o", color=color, label=label)
    ax.set_xlabel("Mean score"); ax.set_ylabel("Observed pit rate (corrected stops)")
    ax.set_title("Before and after (held-out races)"); ax.legend()
    fig.savefig(FIGURES_DIR / "calibration_before_after.png"); plt.close(fig)

    print(pooled.round(5).to_string(index=False))
    print(per_race.round(4).to_string(index=False))
    print(f"new model beats constant on {per_race['new_beats_constant'].sum()} of {len(per_race)} races")


if __name__ == "__main__":
    main()
