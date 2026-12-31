"""Smoke tests: the committed model loads and every dashboard page renders."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import pytest
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PAGES = ["streamlit_app.py"] + sorted(
    f"pages/{p.name}" for p in (PROJECT_ROOT / "app" / "pages").glob("*.py")
)


MODEL_DIR = PROJECT_ROOT / "models" / "global"
META = json.loads((MODEL_DIR / "model_metadata.json").read_text())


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
        "compound": ["HARD", "MEDIUM", None], "tyre_life": [1.0, 9.0, 3.0], "pit_probability": [0.034, 0.62, 0.5],
        "pit_in_time": [None, "0 days 01:00:00", None],
    })
    assert replay_data("Test", laps) == {"name": "Test", "laps": 2, "drivers": [
        {"code": "AAA", "team": "T", "lap": [1, 2], "pos": [2, 1], "tyre": "MH", "life": [9, 1], "score": [62, 3], "pit": [1]},
        {"code": "BBB", "team": "T", "lap": [1], "pos": [None], "tyre": "U", "life": [3], "score": [50], "pit": []},
    ]}
