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
