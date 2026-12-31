import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.compare_alert_rules import choose, score_rule


def _laps():
    # A stops on lap 5 after two high laps. B has one high lap and never stops.
    return pd.DataFrame({
        "year": 2025, "race_name": "R", "driver": ["A"] * 6 + ["B"] * 6, "lap_number": [*range(1, 7)] * 2,
        "score": [0, 0, .3, .3, 0, 0, 0, .3, 0, 0, 0, 0], "pit_in_time": [None] * 4 + ["x"] + [None] * 7,
        "will_pit_next_3_laps": [0, 1, 1, 1, 0, 0] + [0] * 6})


def test_score_rule_counts_laps_and_stops():
    plain, two = (score_rule(_laps(), 0.2, kind) for kind in ("threshold", "two_laps"))
    assert (plain["alert_share"], plain["precision"], plain["stops_warned"]) == (3 / 12, 2 / 3, 1)
    assert (two["alert_share"], two["precision"], two["stops_warned"]) == (1 / 12, 1, 1)


def test_choose_takes_the_strictest_line_that_still_warns_of_enough_stops():
    rules = pd.DataFrame([("threshold", .1, .20, .8), ("threshold", .2, .25, .7), ("threshold", .3, .4, .5),
                          ("two_laps", .1, .255, .7)], columns=["kind", "threshold", "precision", "stops_warned"])
    assert choose(rules)["threshold"] == .2  # two laps running is only 0.5 points better
