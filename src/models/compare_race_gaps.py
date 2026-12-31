"""Do race gaps and rivals' stops improve the deployed model?

Rules: docs/superpowers/plans/2026-12-31-race-gaps-and-alerts.md. Without
``--final`` only training races are scored. ``--final`` scores the winner on 2026.

CLI::

    python src/models/compare_race_gaps.py
    python src/models/compare_race_gaps.py --final both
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.race_gaps import GAP_COLUMNS, RACE_GAP_COLUMNS, RIVAL_COLUMNS, add_race_gap_features  # noqa: E402
from src.models.check_new_season import DEPLOYED_REF  # noqa: E402
from src.models.compare_seasons import by_race  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    DEPLOYED_MODEL,
    PROCESSED_DIR,
    REPORTS_DIR,
    build_models,
    calibrate_boosting,
    left_out_chances,
    left_out_scores,
    load_model_ready,
    load_seasons,
    select_features,
)

CANDIDATES = {"deployed": [], "gaps": GAP_COLUMNS, "rivals": RIVAL_COLUMNS, "both": RACE_GAP_COLUMNS}


def base_features(df: pd.DataFrame, extra):
    """The features of the model before this change, plus ``extra``."""
    X, y, names = select_features(df.drop(columns=RACE_GAP_COLUMNS))
    return pd.concat([X, df[extra].reset_index(drop=True)], axis=1), y.to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the model with and without race gaps.")
    parser.add_argument("--final", choices=list(CANDIDATES)[1:], help="Score this candidate on 2026")
    final = parser.parse_args().final

    def deployed_file(name: str) -> io.BytesIO:
        return io.BytesIO(subprocess.check_output(["git", "show", f"{DEPLOYED_REF}:models/global/{name}"],
                                                  cwd=PROJECT_ROOT))

    meta = json.load(deployed_file("model_metadata.json"))
    df = load_seasons()
    df = add_race_gap_features(df[~df["race_name"].isin(meta["test_races"])])
    circuits = df["race_name"].to_numpy()

    if not final:
        races, rows, before = df["race_name"] + " " + df["year"].astype(str), [], None
        for name, extra in CANDIDATES.items():
            X, y = base_features(df, extra)
            p = left_out_chances(left_out_scores(DEPLOYED_MODEL, X, y, circuits), y, circuits)
            per_race = by_race(races, y, p)
            before = per_race["log_loss"] if before is None else before
            rows.append({"model": name, "features": X.shape[1], "mean_race_log_loss": per_race["log_loss"].mean(),
                         "mean_race_brier": per_race["brier"].mean(), "roc_auc": roc_auc_score(y, p),
                         "races_better": int((per_race["log_loss"] < before).sum()), "races": len(per_race)})
        out = pd.DataFrame(rows)
        out.to_csv(REPORTS_DIR / "race_gap_training_comparison.csv", index=False)
        print(out.round(4).to_string(index=False))
        return

    X, y = base_features(df, CANDIDATES[final])
    model = calibrate_boosting(build_models()[DEPLOYED_MODEL].fit(X, y), X, y, circuits)
    new = add_race_gap_features(load_model_ready(PROCESSED_DIR / "2026" / "model_ready_all_tracks.csv"))
    X_new, y_new = base_features(new, CANDIDATES[final])
    scores = {
        "deployed": joblib.load(deployed_file("pit_strategy_model.pkl")).predict_proba(
            X_new.reindex(columns=meta["features"], fill_value=0))[:, 1],
        final: model.predict_proba(X_new.reindex(columns=X.columns, fill_value=0))[:, 1],
    }
    late = (new["total_laps"] - new["lap_number"] < 5).to_numpy()
    out = pd.DataFrame([{"model": label, "laps": len(p), "observed": y_new.mean(), "mean_score": p.mean(),
                         "log_loss": log_loss(y_new, p), "brier": brier_score_loss(y_new, p),
                         "roc_auc": roc_auc_score(y_new, p), "last5_observed": y_new[late].mean(),
                         "last5_mean_score": p[late].mean()} for label, p in scores.items()])
    per_race = pd.concat([by_race(new["race_name"], y_new, p).assign(model=label) for label, p in scores.items()])
    out.to_csv(REPORTS_DIR / "race_gap_final_check.csv", index=False)
    per_race.to_csv(REPORTS_DIR / "race_gap_final_check_by_race.csv", index=False)
    brier = per_race.pivot(index="race", columns="model", values="brier")
    brier["better"] = brier[final] < brier["deployed"]
    print(out.round(4).T.to_string(header=False))
    print(brier.round(4).to_string())
    print(f"better in {brier['better'].sum()} of {len(brier)} races")


if __name__ == "__main__":
    main()
