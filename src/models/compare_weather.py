"""Compare the three baseline models with and without weather features.

Both arms always see identical rows and folds. Two evaluations:

1. The original ``GroupShuffleSplit`` hold-out (must reproduce
   ``global_model_metrics.csv`` without weather).
2. Leave-one-race-out across all races, giving one paired difference per race.

Nothing is tuned and no model is saved.

CLI::

    python src/models/compare_weather.py --year 2025
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import WEATHER_COLUMNS  # noqa: E402
from src.features.race_gaps import RACE_GAP_COLUMNS  # noqa: E402
from src.models.train_global_model import (  # noqa: E402
    PROCESSED_DIR,
    REPORTS_DIR,
    build_models,
    evaluate,
    load_model_ready,
    race_aware_split,
    select_features,
)

ARMS = {"without_weather": [], "with_weather": WEATHER_COLUMNS}
CV_METRICS = ["precision", "recall", "f1", "roc_auc"]
DECISION_MODEL = "logistic_regression"  # the deployed model family
DECISION_METRICS = ["f1", "roc_auc"]


def _fit_evaluate(name, arm, X, y, train_idx, test_idx) -> dict:
    model = build_models()[name]
    if arm == "with_weather":  # train-fold medians for any unjoined lap
        model = make_pipeline(SimpleImputer(strategy="median"), model)
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    return evaluate(model, X.iloc[test_idx], y.iloc[test_idx])


def summarize_differences(per_race: pd.DataFrame) -> pd.DataFrame:
    """Paired with-minus-without statistics across races, per model and metric.

    ``clearly_helps`` means the mean difference is more than two standard errors
    above zero. Fold models share training data, so this interval is, if
    anything, too narrow.
    """
    rows = []
    for name, group in per_race.groupby("model", sort=False):
        for metric in CV_METRICS:
            without, with_ = group[f"{metric}_without_weather"], group[f"{metric}_with_weather"]
            delta = with_ - without
            se = delta.std(ddof=1) / np.sqrt(len(delta))
            rows.append(
                {
                    "model": name,
                    "metric": metric,
                    "n_races": len(delta),
                    "mean_without_weather": without.mean(),
                    "mean_with_weather": with_.mean(),
                    "mean_difference": delta.mean(),
                    "sd_difference": delta.std(ddof=1),
                    "se_difference": se,
                    "ci_low": delta.mean() - 2 * se,
                    "ci_high": delta.mean() + 2 * se,
                    "min_difference": delta.min(),
                    "median_difference": delta.median(),
                    "max_difference": delta.max(),
                    "races_better": int((delta > 1e-12).sum()),
                    "races_worse": int((delta < -1e-12).sum()),
                    "races_tied": int((delta.abs() <= 1e-12).sum()),
                    "clearly_helps": bool(delta.mean() - 2 * se > 0),
                }
            )
    return pd.DataFrame(rows)


def weather_clearly_helps(summary: pd.DataFrame) -> bool:
    """Decision rule, fixed before the first run: F1 and ROC AUC both clear zero."""
    chosen = summary[
        (summary["model"] == DECISION_MODEL) & summary["metric"].isin(DECISION_METRICS)
    ]
    return bool(chosen["clearly_helps"].all())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models with and without weather.")
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    df = load_model_ready(PROCESSED_DIR / str(args.year) / "model_ready_all_tracks.csv")
    df = df.drop(columns=RACE_GAP_COLUMNS)  # added after this comparison
    groups = df["race_name"]
    matrices = {arm: select_features(df, extra)[:2] for arm, extra in ARMS.items()}
    X_base, y = matrices["without_weather"]
    train_idx, test_idx = race_aware_split(X_base, y, groups)

    single = pd.DataFrame(
        [
            {"model": name, "arm": arm,
             **_fit_evaluate(name, arm, X, y, train_idx, test_idx)}
            for name in build_models()
            for arm, (X, _) in matrices.items()
        ]
    )
    reference = pd.read_csv(REPORTS_DIR / "global_model_metrics.csv").set_index("model")
    baseline = single[single["arm"] == "without_weather"].set_index("model")[reference.columns]
    if not np.allclose(baseline.loc[reference.index], reference, atol=1e-9, rtol=0):
        raise SystemExit(f"No-weather run does not reproduce the saved metrics:\n{baseline}")
    single.to_csv(REPORTS_DIR / "weather_single_split_metrics.csv", index=False)

    folds = list(LeaveOneGroupOut().split(X_base, y, groups))
    rows = []
    for name in build_models():
        for train, test in folds:
            row = {"model": name, "race_name": groups.iloc[test[0]], "n_laps": len(test),
                   "n_positives": int(y.iloc[test].sum())}
            for arm, (X, _) in matrices.items():
                metrics = _fit_evaluate(name, arm, X, y, train, test)
                row.update({f"{m}_{arm}": metrics[m] for m in CV_METRICS})
            row.update(
                {f"{m}_difference": row[f"{m}_with_weather"] - row[f"{m}_without_weather"]
                 for m in CV_METRICS}
            )
            rows.append(row)
    per_race = pd.DataFrame(rows)
    per_race.to_csv(REPORTS_DIR / "weather_grouped_cv_per_race.csv", index=False)
    summary = summarize_differences(per_race)
    summary.to_csv(REPORTS_DIR / "weather_grouped_cv_summary.csv", index=False)

    print(single[["model", "arm", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))
    print(summary.drop(columns=["se_difference"]).to_string(index=False))
    print("weather clearly helps:", weather_clearly_helps(summary))


if __name__ == "__main__":
    main()
