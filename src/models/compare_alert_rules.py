"""Can a stricter alert rule cut false alerts without missing too many stops?

Rules: docs/superpowers/plans/2026-12-31-race-gaps-and-alerts.md. Without
``--final`` only training races are used. ``--final`` scores the winning rule,
and today's rule, on 2026. It scores the model saved at the time, so its report
stops being a record of this test once the model is retrained.

CLI::

    python src/models/compare_alert_rules.py
    python src/models/compare_alert_rules.py --final
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_global_model import (  # noqa: E402
    DEPLOYED_MODEL,
    MODEL_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    left_out_chances,
    left_out_scores,
    load_model_ready,
    load_seasons,
    select_features,
)

DRIVER = ["year", "race_name", "driver"]
THRESHOLDS = np.arange(5, 61) / 200  # 2.5% to 30%, in steps of 0.5 points
MIN_STOPS_WARNED = 2 / 3
TIE = 0.01


def alerts(laps: pd.DataFrame, threshold: float, kind: str) -> pd.Series:
    """Alert flags for laps with a ``score``. ``two_laps`` needs two laps in a row above it."""
    above = laps["score"] >= threshold
    if kind == "two_laps":
        ordered = laps.sort_values([*DRIVER, "lap_number"])
        before = above.loc[ordered.index].groupby([ordered[k] for k in DRIVER]).shift(fill_value=False)
        above &= before.reindex(laps.index)
    return above


def score_rule(laps: pd.DataFrame, threshold: float, kind: str) -> dict:
    """Alert precision by lap, and the share of real stops with an alert in the three laps before."""
    alert = alerts(laps, threshold, kind)
    flagged = laps.assign(alert=alert).set_index([*DRIVER, "lap_number"])["alert"]
    stops = laps[laps["pit_in_time"].notna() & (laps["lap_number"] > 1)]
    warned = np.zeros(len(stops), dtype=bool)
    for back in (1, 2, 3):
        keys = pd.MultiIndex.from_frame(stops[[*DRIVER, "lap_number"]].assign(lap_number=stops["lap_number"] - back))
        warned |= flagged.reindex(keys).fillna(False).to_numpy(dtype=bool)
    return {"kind": kind, "threshold": threshold, "alert_share": alert.mean(),
            "precision": laps.loc[alert, TARGET_COLUMN].mean(), "stops_warned": warned.mean(), "stops": len(stops)}


def choose(rules: pd.DataFrame) -> pd.Series:
    """The strictest threshold of each kind that warns of enough stops, then the more precise kind."""
    enough = rules[rules["stops_warned"] >= MIN_STOPS_WARNED]
    best = enough.loc[enough.groupby("kind")["threshold"].idxmax()].set_index("kind", drop=False)
    gain = best.loc["two_laps", "precision"] - best.loc["threshold", "precision"]
    return best.loc["two_laps" if gain > TIE else "threshold"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare alert rules.")
    parser.add_argument("--final", action="store_true", help="Score the winning rule on 2026")
    final = parser.parse_args().final
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())
    path = REPORTS_DIR / "alert_rules_training.csv"

    if not final:
        df = load_seasons()
        X, y, _ = select_features(df)
        train = ~df["race_name"].isin(meta["test_races"])
        laps, circuits = df[train].copy(), df.loc[train, "race_name"]
        laps["score"] = left_out_chances(left_out_scores(DEPLOYED_MODEL, X[train], y[train], circuits),
                                         y[train], circuits)
        rate = float(y[train].mean())  # today's rule
        rules = pd.DataFrame([score_rule(laps, t, k) for k in ("threshold", "two_laps") for t in THRESHOLDS])
        rules.to_csv(path, index=False)
        print(pd.DataFrame([score_rule(laps, rate, "threshold")]).round(4).to_string(index=False))
        print(rules[rules["threshold"].between(0.06, 0.2)].round(4).to_string(index=False))
        print("chosen:", choose(rules).to_dict())
        return

    laps = load_model_ready(PROCESSED_DIR / "2026" / "model_ready_all_tracks.csv")
    X, _, _ = select_features(laps)
    model = joblib.load(MODEL_DIR / "pit_strategy_model.pkl")
    laps["score"] = model.predict_proba(X.reindex(columns=meta["features"], fill_value=0))[:, 1]
    chosen = choose(pd.read_csv(path))
    out = pd.DataFrame([{"rule": "training pit rate", **score_rule(laps, meta["training_pit_rate"], "threshold")},
                        {"rule": "chosen", **score_rule(laps, chosen["threshold"], chosen["kind"])}])
    out.to_csv(REPORTS_DIR / "alert_rules_final_check.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
