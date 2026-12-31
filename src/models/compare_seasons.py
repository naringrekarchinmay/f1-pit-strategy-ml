"""Does training on the 2023 and 2024 seasons beat the 2025-only model?

Rules: docs/superpowers/plans/2026-12-31-more-seasons.md. The held-out circuits
stay out of training in every season. Without ``--final`` only training races
are scored. ``--final`` scores the winner on the held-out circuits.

CLI::

    python src/models/compare_seasons.py
    python src/models/compare_seasons.py --final logistic_regression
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

from src.features.race_gaps import RACE_GAP_COLUMNS  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    REPORTS_DIR,
    build_models,
    chances,
    fit_sigmoid,
    left_out_chances,
    left_out_scores,
    load_seasons,
    select_features,
)

CANDIDATES = ["logistic_regression", "gradient_boosting"]
# The commit that holds the 2025-only model this comparison was made against.
SHIPPED_REF = "135e88d331b796253ba659071950169fc1b19b90"


def by_race(races, y, p) -> pd.DataFrame:
    rows = []
    for race in pd.unique(races):
        m = (races == race).to_numpy()
        rows.append({"race": race, "laps": int(m.sum()), "observed": y[m].mean(), "mean_score": p[m].mean(),
                     "log_loss": log_loss(y[m], p[m], labels=[0, 1]), "brier": brier_score_loss(y[m], p[m])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare training on one season and on three.")
    parser.add_argument("--final", choices=CANDIDATES, help="Score this candidate on the held-out circuits")
    final = parser.parse_args().final

    def shipped_file(name: str) -> io.BytesIO:
        return io.BytesIO(subprocess.check_output(["git", "show", f"{SHIPPED_REF}:models/global/{name}"],
                                                  cwd=PROJECT_ROOT))

    df = load_seasons().drop(columns=RACE_GAP_COLUMNS)  # added after this comparison
    X, y, names = select_features(df)
    y = y.to_numpy()
    races = df["race_name"] + " " + df["year"].astype(str)
    meta = json.load(shipped_file("model_metadata.json"))
    train = ~df["race_name"].isin(meta["test_races"]).to_numpy()
    circuits = df.loc[train, "race_name"].to_numpy()

    if not final:
        rows = []
        for name in CANDIDATES:
            p = left_out_chances(left_out_scores(name, X[train], y[train], circuits), y[train], circuits)
            races_df = by_race(races[train].reset_index(drop=True), y[train], p)
            rows.append({"model": name, "races": len(races_df), "mean_race_log_loss": races_df["log_loss"].mean(),
                         "mean_race_brier": races_df["brier"].mean(), "roc_auc": roc_auc_score(y[train], p)})
        out = pd.DataFrame(rows)
        out.to_csv(REPORTS_DIR / "season_training_comparison.csv", index=False)
        print(out.round(4).to_string(index=False))
        return

    model = build_models()[final].fit(X[train], y[train])
    sigmoid = fit_sigmoid(left_out_scores(final, X[train], y[train], circuits), y[train])
    shipped = joblib.load(shipped_file("pit_strategy_model.pkl"))
    scores = {
        "constant rate": np.full(len(y), y[train].mean()),
        "shipped (2025 only)": shipped.predict_proba(X.reindex(columns=meta["features"], fill_value=0))[:, 1],
        f"{final} (2023 to 2025)": chances(sigmoid, model.decision_function(X)),
    }
    late = (df["total_laps"] - df["lap_number"] < 5).to_numpy()
    groups = {"fresh": ~train & (df["year"] < 2025).to_numpy(), "old check": ~train & (df["year"] == 2025).to_numpy()}
    rows, race_rows = [], []
    for group, m in groups.items():
        for label, p in scores.items():
            rows.append({"group": group, "model": label, "laps": int(m.sum()), "observed": y[m].mean(),
                         "mean_score": p[m].mean(), "log_loss": log_loss(y[m], p[m]),
                         "brier": brier_score_loss(y[m], p[m]), "roc_auc": roc_auc_score(y[m], p[m]),
                         "last5_observed": y[m & late].mean(), "last5_mean_score": p[m & late].mean()})
            race_rows.append(by_race(races[m].reset_index(drop=True), y[m], p[m]).assign(group=group, model=label))
    out, per_race = pd.DataFrame(rows), pd.concat(race_rows)
    out.to_csv(REPORTS_DIR / "season_final_check.csv", index=False)
    per_race.to_csv(REPORTS_DIR / "season_final_check_by_race.csv", index=False)
    print(out.round(4).to_string(index=False))
    print(per_race.pivot(index=["group", "race"], columns="model", values="brier").round(4).to_string())


if __name__ == "__main__":
    main()
