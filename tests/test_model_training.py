"""Tests for the global pit-strategy model training module."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import train_global_model as training
from src.models.compare_calibration import choose
from src.models.train_global_model import (
    build_models,
    calibrate_boosting,
    chances,
    fit_sigmoid,
    left_out_scores,
    race_aware_split,
    select_features,
)


def _toy_model_ready(n_races=4, laps=40):
    rows = []
    for r in range(n_races):
        for l in range(1, laps + 1):
            rows.append(
                {
                    "year": 2025, "race_name": f"R{r}", "driver": "VER",
                    "lap_number": l, "tyre_life": l % 20, "stint": 1 + l // 20,
                    "compound": "SOFT" if l % 2 else "MEDIUM",
                    "lap_percentage": l / laps, "total_laps": laps,
                    "current_stint_lap": l % 20, "laps_since_pit": l % 20,
                    "pit_stop_count_so_far": l // 20, "has_pitted": int(l > 20),
                    "laps_since_last_pit": l % 20, "is_green_flag": 1,
                    "is_safety_car": 0, "is_vsc": 0, "safety_car_or_vsc_flag": 0,
                    "position": 1 + (l % 5), "position_change": 0, "fresh_tyre": 1,
                    "round_number": r + 1, "track_name": f"R{r}", "session_type": "R",
                    "team": "RB", "is_pit_lap": l % 20 == 0,
                    "will_pit_next_3_laps": int(l % 20 >= 17),
                }
            )
    return pd.DataFrame(rows)


def test_race_aware_split_keeps_races_disjoint():
    df = _toy_model_ready()
    X, y, _ = select_features(df)
    train_idx, test_idx = race_aware_split(X, y, df["race_name"], test_size=0.5)
    train_races = set(df.iloc[train_idx]["race_name"])
    test_races = set(df.iloc[test_idx]["race_name"])
    assert train_races.isdisjoint(test_races)
    assert len(test_races) >= 1


def test_select_features_excludes_leakage():
    df = _toy_model_ready()
    X, y, names = select_features(df)
    for bad in ["pit_in_time", "pit_out_time", "pit_in_lap", "pit_out_lap",
                "will_pit_next_3_laps", "lap_time"]:
        assert bad not in names
    assert len(X) == len(y)


def test_build_models_returns_three_estimators():
    models = build_models()
    assert {"logistic_regression", "random_forest", "gradient_boosting"} <= set(models)


def test_models_fit_and_predict_on_small_sample():
    # Phase 11: the training pieces must run on a small sample without error.
    df = _toy_model_ready()
    X, y, _ = select_features(df)
    train_idx, test_idx = race_aware_split(X, y, df["race_name"], test_size=0.5)
    for name, model in build_models().items():
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[test_idx])
        assert len(preds) == len(test_idx)
        assert set(np.unique(preds)) <= {0, 1}


def test_calibration_folds_the_sigmoid_in_and_matches_the_positive_rate():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    y = pd.Series((rng.random(600) < 1 / (1 + np.exp(3 - X["a"]))).astype(int))
    races = np.repeat(list("ABCDEF"), 100)
    model = build_models()["gradient_boosting"].fit(X, y)
    sigmoid = fit_sigmoid(left_out_scores("gradient_boosting", X, y, races), y)
    expected = chances(sigmoid, model.decision_function(X))
    calibrate_boosting(model, X, y, races)
    # The sigmoid is folded into the booster, and must act as if applied on top of it.
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], expected)
    assert abs(model.predict_proba(X)[:, 1].mean() - y.mean()) < 0.02


@pytest.mark.parametrize("unweighted, expected", [(0.0804, "unweighted"), (0.0810, "sigmoid")])
def test_choose_takes_the_simpler_method_only_within_the_tie(unweighted, expected):
    brier = pd.Series({"unweighted": unweighted, "prior_shift": 0.0810, "sigmoid": 0.0800, "isotonic": 0.0800})
    assert choose(brier) == expected


def test_training_calibrates_on_training_races_only(tmp_path, monkeypatch):
    df = _toy_model_ready(n_races=8)
    for r in range(8):  # a different pit rate per race, so train and test rates differ
        df.loc[r * 40:r * 40 + r, "will_pit_next_3_laps"] = 1
    # A second season of the same circuits: they must stay on the same side of the split.
    df = pd.concat([df, df.assign(year=2024)], ignore_index=True)
    for name in ("MODEL_DIR", "REPORTS_DIR", "FIGURES_DIR"):
        monkeypatch.setattr(training, name, tmp_path)
    seen = []
    monkeypatch.setattr(training, "calibrate_boosting",
                        lambda model, X, y, circuits: seen.extend(circuits) or calibrate_boosting(model, X, y, circuits))

    meta = training.train_global_model(df)["metadata"]

    train = df[~df["race_name"].isin(meta["test_races"])]
    assert set(seen) == set(train["race_name"])
    assert meta["n_train_races"] == 2 * train["race_name"].nunique()
    assert meta["training_pit_rate"] == pytest.approx(train["will_pit_next_3_laps"].mean())
