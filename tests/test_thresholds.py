import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.evaluate_thresholds import best_threshold, by_race, sweep_thresholds


def test_best_threshold_separates_the_classes():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.7, 0.9])
    assert best_threshold(sweep_thresholds(y, proba)) == 0.61


def test_by_race_adds_pooled_row():
    out = by_race([1, 0, 1], np.array([0.9, 0.9, 0.1]), ["A", "A", "B"], 0.5, "default")
    assert out["race_name"].tolist() == ["A", "B", "All held-out races"]
    assert out["recall"].tolist() == [1.0, 0.0, 0.5]
