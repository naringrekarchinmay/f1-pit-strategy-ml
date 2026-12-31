"""Score the deployed model, unchanged, on a season it has never seen.

Rules and marks: docs/superpowers/plans/2026-12-31-test-on-2026.md.

CLI::

    python src/models/check_new_season.py --year 2026
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.compare_seasons import SHIPPED_REF, by_race  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    load_model_ready,
    load_seasons,
    select_features,
)

DEPLOYED_REF = "d245ad0746efff7c465c9fb35f001764cb63c224"


def settled_range(differences, draws: int = 10_000) -> tuple[float, float]:
    """95% range of the mean per-race difference when the races are resampled."""
    d = np.asarray(differences)
    means = d[np.random.default_rng(42).integers(len(d), size=(draws, len(d)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the deployed model on an unseen season.")
    parser.add_argument("--year", type=int, default=2026)
    year = parser.parse_args().year

    df = load_model_ready(PROCESSED_DIR / str(year) / "model_ready_all_tracks.csv")
    X, y, _ = select_features(df)
    y, races = y.to_numpy(), df["race_name"]

    scores, alerts = {}, {}
    for label, ref in (("deployed", DEPLOYED_REF), ("before (2025 only)", SHIPPED_REF)):
        def saved(name: str) -> io.BytesIO:
            return io.BytesIO(subprocess.check_output(["git", "show", f"{ref}:models/global/{name}"], cwd=PROJECT_ROOT))
        meta = json.load(saved("model_metadata.json"))
        model = joblib.load(saved("pit_strategy_model.pkl"))
        scores[label] = model.predict_proba(X.reindex(columns=meta["features"], fill_value=0))[:, 1]
        alerts[label] = meta["alert_threshold"]
    # The deployed model alerts at its training pit rate, which is also the constant guess.
    scores["constant rate"] = np.full(len(y), alerts["deployed"])

    held_out = meta["test_races"]  # both models share the same held-out circuits
    trained_on = set(load_seasons()["race_name"]) - set(held_out)
    known = races.isin(trained_on).to_numpy()
    late = (df["total_laps"] - df["lap_number"] < 5).to_numpy()
    rows = []
    for group, m in {"all": np.ones(len(y), bool), "new circuits": ~known, "known circuits": known}.items():
        for label, p in scores.items():
            row = {"group": group, "model": label, "races": races[m].nunique(), "laps": int(m.sum()),
                   "observed": y[m].mean(), "mean_score": p[m].mean(), "log_loss": log_loss(y[m], p[m]),
                   "brier": brier_score_loss(y[m], p[m]), "roc_auc": roc_auc_score(y[m], p[m]),
                   "last5_observed": y[m & late].mean(), "last5_mean_score": p[m & late].mean()}
            if label in alerts:
                pred = p[m] >= alerts[label]
                row |= {"alert_share": pred.mean(), "precision": precision_score(y[m], pred),
                        "recall": recall_score(y[m], pred)}
            rows.append(row)
    out = pd.DataFrame(rows)
    per_race = pd.concat([by_race(races, y, p).assign(model=label) for label, p in scores.items()])
    out.to_csv(REPORTS_DIR / f"new_season_check_{year}.csv", index=False)
    per_race.to_csv(REPORTS_DIR / f"new_season_check_{year}_by_race.csv", index=False)

    brier = per_race.pivot(index="race", columns="model", values="brier")
    print(out.round(4).T.to_string(header=False))
    print(brier.round(4).to_string())
    for other in ("constant rate", "before (2025 only)"):
        d = brier["deployed"] - brier[other]
        low, high = settled_range(d)
        print(f"deployed against {other}: better in {(d < 0).sum()} of {len(d)} races, "
              f"mean Brier difference {d.mean():+.4f}, 95% range {low:+.4f} to {high:+.4f}")


if __name__ == "__main__":
    main()
