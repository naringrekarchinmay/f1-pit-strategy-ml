"""Smoke tests: the committed model loads and every dashboard page renders."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import pytest
from sklearn.exceptions import InconsistentVersionWarning
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PAGES = ["streamlit_app.py"] + sorted(
    f"pages/{p.name}" for p in (PROJECT_ROOT / "app" / "pages").glob("*.py")
)


def test_saved_model_loads_with_installed_sklearn():
    model_dir = PROJECT_ROOT / "models" / "global"
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(model_dir / "pit_strategy_model.pkl")
    meta = json.loads((model_dir / "model_metadata.json").read_text())
    assert model.n_features_in_ == len(meta["features"])


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page, monkeypatch):
    # `streamlit run` puts the entry script's folder on sys.path; AppTest does not.
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "app"))
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / page), default_timeout=60).run()
    assert not app.exception
    assert not app.error
