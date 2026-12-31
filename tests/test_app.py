"""Smoke tests: the committed model loads and every dashboard page renders."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
import pytest
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_global_model import select_features  # noqa: E402

PAGES = ["streamlit_app.py"] + sorted(
    f"views/{p.name}" for p in (PROJECT_ROOT / "app" / "views").glob("*.py")
)


MODEL_DIR = PROJECT_ROOT / "models" / "global"
META = json.loads((MODEL_DIR / "model_metadata.json").read_text())


def test_metadata_has_a_usable_alert_threshold():
    assert 0 < META["alert_threshold"] < 1


@pytest.mark.skipif(
    sklearn.__version__ != META["sklearn_version"],
    reason=f"saved model needs scikit-learn {META['sklearn_version']}",
)
def test_saved_model_is_calibrated():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/2025/model_ready_all_tracks.csv")
    X, y, _ = select_features(df)
    X = X.reindex(columns=META["features"], fill_value=0)
    held_out = df["race_name"].isin(META["test_races"]).to_numpy()
    scores = joblib.load(MODEL_DIR / "pit_strategy_model.pkl").predict_proba(X[held_out])[:, 1]
    assert abs(scores.mean() - y[held_out].mean()) < 0.025


def test_pinned_sklearn_matches_the_saved_model():
    requirements = (PROJECT_ROOT / "requirements.txt").read_text().splitlines()
    assert f"scikit-learn=={META['sklearn_version']}" in requirements


@pytest.mark.skipif(
    sklearn.__version__ != META["sklearn_version"],
    reason=f"saved model needs scikit-learn {META['sklearn_version']}",
)
def test_saved_model_loads_with_pinned_sklearn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(MODEL_DIR / "pit_strategy_model.pkl")
    assert model.n_features_in_ == len(META["features"])


@pytest.mark.skipif(
    sklearn.__version__ != META["sklearn_version"],
    reason=f"saved model needs scikit-learn {META['sklearn_version']}",
)
def test_predictions_page_scores_a_race(monkeypatch):
    # The page stops early, without an error, when the model or its data cannot be read.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "app"))
    app = AppTest.from_file(str(PROJECT_ROOT / "app/views/4_Model_Predictions.py"), default_timeout=60).run()
    table = next(d.value for d in app.dataframe if "pit_probability" in d.value)
    assert table["pit_probability"].between(0, 1).all() and table["pit_probability"].nunique() > 50


def test_changed_files_are_read_again(tmp_path, monkeypatch):
    # The live app keeps running through a deploy, so it must notice new files by itself.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "app"))
    import os

    import _shared

    monkeypatch.setattr(_shared, "MODEL_DIR", tmp_path)
    csv, model = tmp_path / "x.csv", tmp_path / "pit_strategy_model.pkl"
    for version in (1, 2):
        csv.write_text(f"a\n{version}\n")
        joblib.dump(version, model)
        for path in (csv, model):
            os.utime(path, ns=(version, version))
        assert _shared.safe_read_csv(str(csv))["a"].tolist() == [version]
        assert _shared.load_model() == version
    monkeypatch.setattr(_shared.pd, "read_csv", lambda _: pytest.fail("an unchanged file was read again"))
    assert _shared.safe_read_csv(str(csv))["a"].tolist() == [2]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page, monkeypatch):
    # `streamlit run` puts the entry script's folder on sys.path; AppTest does not.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "app"))
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / page), default_timeout=60).run()
    assert not app.exception
    assert not app.error


def test_replay_data_keeps_every_driver_lap_and_stop(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "app"))
    import pandas as pd
    from _night import replay_data

    laps = pd.DataFrame({
        "driver": ["AAA", "AAA", "BBB"], "team": "T", "lap_number": [2.0, 1.0, 1.0], "position": [1.0, 2.0, None],
        "compound": ["HARD", "MEDIUM", None], "tyre_life": [1.0, 9.0, 3.0], "pit_probability": [0.0734, 0.62, 0.005],
        "pit_in_time": [None, "0 days 01:00:00", None],
    })
    assert replay_data("Test", laps, 0.0838) == {"name": "Test", "laps": 2, "alert": 8.4, "drivers": [
        {"code": "AAA", "team": "T", "lap": [1, 2], "pos": [2, 1], "tyre": "MH", "life": [9, 1], "score": [62.0, 7.3], "pit": [1]},
        {"code": "BBB", "team": "T", "lap": [1], "pos": [None], "tyre": "U", "life": [3], "score": [0.5], "pit": []},
    ]}
