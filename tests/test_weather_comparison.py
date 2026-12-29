import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.compare_weather import CV_METRICS, summarize_differences, weather_clearly_helps


def _per_race(deltas):
    frame = {"model": ["logistic_regression"] * len(deltas)}
    for metric in CV_METRICS:
        frame[f"{metric}_without_weather"] = [0.5] * len(deltas)
        frame[f"{metric}_with_weather"] = [0.5 + d for d in deltas]
    return pd.DataFrame(frame)


def test_noisy_gain_is_not_a_clear_win():
    summary = summarize_differences(_per_race([0.3, -0.2, 0.0]))
    assert summary["mean_difference"].iloc[0] > 0
    assert (summary[["races_better", "races_worse", "races_tied"]].iloc[0] == 1).all()
    assert not weather_clearly_helps(summary)


def test_consistent_gain_is_a_clear_win():
    assert weather_clearly_helps(summarize_differences(_per_race([0.10, 0.11, 0.09, 0.10])))
