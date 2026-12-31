"""Train the global pit-strategy model on the 2023, 2024 and 2025 seasons.

Predicts the binary target ``will_pit_next_3_laps`` using only leakage-safe
features. Validation is **race-aware**: whole circuits are held out of training, in
every season, via ``GroupShuffleSplit`` on ``race_name`` (never a plain random row
split), because random splitting would leak within-race correlations and overstate
performance.

CLI::

    python src/models/train_global_model.py
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless figure rendering
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import (  # noqa: E402
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    TARGET_COLUMN,
)
from src.features.race_gaps import RACE_GAP_COLUMNS  # noqa: E402
from src import plotting as pal  # noqa: E402
from src.plotting import apply_dark_theme  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
MODEL_DIR = PROJECT_ROOT / "models" / "global"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_global_model")

# Categorical features that are one-hot encoded.
CATEGORICAL_FEATURES = ["compound"]

SEASONS = (2023, 2024, 2025)
# Chosen on the training races by compare_seasons.py, then checked once on fresh races.
DEPLOYED_MODEL = "gradient_boosting"
# Chosen on the training races by compare_alert_rules.py: fewer false alerts than the pit rate gives.
ALERT_THRESHOLD = 0.125


# --------------------------------------------------------------------------- #
# Data prep
# --------------------------------------------------------------------------- #
def load_model_ready(path: str | Path) -> pd.DataFrame:
    """Load the model-ready dataset produced by feature engineering."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model-ready dataset not found: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded model-ready dataset %s (%d rows)", path, len(df))
    return df


def load_seasons() -> pd.DataFrame:
    """Load every training season as one frame."""
    return pd.concat([load_model_ready(PROCESSED_DIR / str(year) / "model_ready_all_tracks.csv")
                      for year in SEASONS], ignore_index=True)


def select_features(df: pd.DataFrame, extra_features=()):
    """Return ``(X, y, feature_names)`` using only safe, leakage-free features.

    Numeric features are kept as-is; ``compound`` is one-hot encoded. Rows with a
    missing target are dropped. ``extra_features`` are opt-in numeric columns whose
    missing values are left as NaN for the caller to impute. Returns a numeric feature matrix ready for sklearn.
    """
    df = df.copy()
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not in dataset.")
    df = df[df[TARGET_COLUMN].notna()].copy()
    y = df[TARGET_COLUMN].astype(int)

    numeric_feats = [
        c
        for c in FEATURE_COLUMNS
        if c in df.columns and c not in CATEGORICAL_FEATURES and c not in LEAKAGE_COLUMNS
    ]
    X = df[numeric_feats].copy()
    # Coerce booleans / numerics; fill residual NA with 0 (e.g. position).
    for col in numeric_feats:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.fillna(0)
    for col in extra_features:
        X[col] = pd.to_numeric(df[col], errors="coerce")

    # One-hot encode present categorical features.
    for cat in CATEGORICAL_FEATURES:
        if cat in df.columns:
            dummies = pd.get_dummies(df[cat].astype("string").fillna("UNKNOWN"), prefix=cat)
            X = pd.concat([X.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)

    # Trees break ties by column order: keep the order that was tested, race gaps last.
    X = X[sorted(X.columns, key=RACE_GAP_COLUMNS.__contains__)]
    feature_names = list(X.columns)
    return X.reset_index(drop=True), y.reset_index(drop=True), feature_names


def race_aware_split(X, y, groups, test_size: float = 0.25, random_state: int = 42):
    """Split indices keeping whole races (groups) disjoint between train/test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    return train_idx, test_idx


def build_models() -> dict:
    """Return the baseline model zoo (simple, interpretable first)."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=2, class_weight="balanced"
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }


def fit_sigmoid(scores, y) -> LogisticRegression:
    return LogisticRegression(C=1e6).fit(np.asarray(scores).reshape(-1, 1), y)


def chances(sigmoid, scores) -> np.ndarray:
    return sigmoid.predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]


def left_out_scores(name: str, X, y, circuits) -> np.ndarray:
    """Raw score for every lap from a model that never saw its circuit, in any season."""
    return cross_val_predict(build_models()[name], X, y, groups=circuits, cv=LeaveOneGroupOut(),
                             method="decision_function", n_jobs=4)


def left_out_chances(raw, y, circuits) -> np.ndarray:
    """Calibrate left-out scores with a sigmoid that never sees the circuit it is used on."""
    raw, y, circuits = np.asarray(raw), np.asarray(y), np.asarray(circuits)
    p = np.empty(len(raw))
    for circuit in np.unique(circuits):
        here = circuits == circuit
        p[here] = chances(fit_sigmoid(raw[~here], y[~here]), raw[here])
    return p


def calibrate_boosting(model: GradientBoostingClassifier, X, y, circuits) -> GradientBoostingClassifier:
    """Rescale a fitted booster so its scores read as chances.

    Fits a sigmoid to scores for circuits the model had not seen, then folds its slope
    and offset into the booster's own step size and starting score. The ranking does
    not change, and the saved file stays a plain scikit-learn model.
    """
    sigmoid = fit_sigmoid(left_out_scores(DEPLOYED_MODEL, X, y, circuits), y)
    start = model.init_.class_prior_[1]
    start = chances(sigmoid, [np.log(start / (1 - start))])[0]
    model.init_.class_prior_ = np.array([1 - start, start])
    model.learning_rate *= sigmoid.coef_[0, 0]
    return model


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(model, X_test, y_test, threshold: float | None = None) -> dict:
    """Compute classification metrics; roc_auc guarded for predict_proba.

    ``threshold`` is the lowest score that counts as an alert (default: the
    model's own ``predict``).
    """
    preds = (model.predict(X_test) if threshold is None
             else (model.predict_proba(X_test)[:, 1] >= threshold).astype(int))
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
    }
    try:
        proba = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = roc_auc_score(y_test, proba)
    except Exception as exc:  # noqa: BLE001
        logger.warning("roc_auc unavailable: %s", exc)
        metrics["roc_auc"] = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return metrics


def _plot_confusion(metrics: dict, path: Path) -> None:
    apply_dark_theme()
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    cmap = LinearSegmentedColormap.from_list("f1red", [pal.SURFACE, pal.ACCENT])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap=cmap)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontweight="bold",
                color="#ffffff" if v > cm.max() / 2 else pal.INK)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["No pit", "Pit ≤3"]); ax.set_yticklabels(["No pit", "Pit ≤3"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (global, held-out races)")
    ax.grid(False)
    cbar = fig.colorbar(im, fraction=0.046)
    cbar.ax.tick_params(colors=pal.MUTED)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _race_level_metrics(model, X_test, y_test, race_test, threshold: float) -> pd.DataFrame:
    rows = []
    df = pd.DataFrame({"race_name": race_test.values, "y": y_test.values})
    df["pred"] = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    for race, g in df.groupby("race_name"):
        rows.append(
            {
                "race_name": race,
                "n_laps": len(g),
                "n_positives": int(g["y"].sum()),
                "accuracy": accuracy_score(g["y"], g["pred"]),
                "precision": precision_score(g["y"], g["pred"], zero_division=0),
                "recall": recall_score(g["y"], g["pred"], zero_division=0),
                "f1": f1_score(g["y"], g["pred"], zero_division=0),
            }
        )
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def train_global_model(df: pd.DataFrame) -> dict:
    """Train and calibrate the deployed model on the training circuits, then save it."""
    X, y, feature_names = select_features(df)
    df = df[df[TARGET_COLUMN].notna()].reset_index(drop=True)
    circuits = df["race_name"]
    races = circuits + " " + df["year"].astype(str)
    train_idx, test_idx = race_aware_split(X, y, circuits)

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    race_test = races.iloc[test_idx]
    logger.info(
        "Race-aware split: %d train rows (%d races), %d test rows (%d races).",
        len(train_idx), races.iloc[train_idx].nunique(),
        len(test_idx), race_test.nunique(),
    )

    model = build_models()[DEPLOYED_MODEL].fit(X_train, y_train)
    calibrate_boosting(model, X_train, y_train, circuits.iloc[train_idx])
    # A calibrated score rarely passes 0.5, so an alert means "clearly more likely than usual".
    deployed = evaluate(model, X_test, y_test, ALERT_THRESHOLD)
    logger.info("Deployed (calibrated, alert at %.3f): %s", ALERT_THRESHOLD,
                {k: round(v, 4) for k, v in deployed.items()})

    # Persist artifacts.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "pit_strategy_model.pkl")
    metadata = {
        "target": TARGET_COLUMN,
        "best_model": DEPLOYED_MODEL,
        "seasons": sorted(int(year) for year in df["year"].unique()),
        "calibration": "sigmoid, fitted on leave-one-circuit-out scores from the training races",
        "training_pit_rate": float(y_train.mean()),
        "alert_threshold": ALERT_THRESHOLD,
        "features": feature_names,
        "validation": "whole circuits held out in every season (GroupShuffleSplit, test_size=0.25, on race_name)",
        "class_balance": y.value_counts(normalize=True).round(4).to_dict(),
        "n_rows": int(len(y)),
        "n_train_races": int(races.iloc[train_idx].nunique()),
        "n_test_races": int(race_test.nunique()),
        "test_races": sorted(circuits.iloc[test_idx].unique().tolist()),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    race_df = _race_level_metrics(model, X_test, y_test, race_test, ALERT_THRESHOLD)
    race_df.insert(0, "model", DEPLOYED_MODEL)
    pd.DataFrame([{"model": DEPLOYED_MODEL, "alert_threshold": ALERT_THRESHOLD, **deployed}]).to_csv(
        REPORTS_DIR / "deployed_model_metrics.csv", index=False)
    race_df.to_csv(REPORTS_DIR / "race_level_model_metrics.csv", index=False)

    _plot_confusion(deployed, FIGURES_DIR / "confusion_matrix_global.png")

    logger.info("Saved model + metadata to %s", MODEL_DIR)
    logger.info("Saved metrics and figures to %s / %s", REPORTS_DIR, FIGURES_DIR)
    return {"best_model": DEPLOYED_MODEL, "metrics": deployed, "metadata": metadata}


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Train the global pit-strategy model.")
    parser.parse_args()
    result = train_global_model(load_seasons())
    print(f"Saved model: {result['best_model']}")


if __name__ == "__main__":
    main()
