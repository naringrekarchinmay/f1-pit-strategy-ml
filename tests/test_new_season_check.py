import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.check_new_season import settled_range


def test_settled_range_tells_a_steady_gain_from_one_lucky_race():
    assert settled_range([-0.01, -0.02, -0.015, -0.01] * 5)[1] < 0
    low, high = settled_range([-0.2] + [0.005] * 19)
    assert low < 0 < high
