"""Export the real numbers the design demos show. Run from the project root.

The demos are a frozen snapshot of the old, uncalibrated model. This script only
runs at commit 92edce63b913958a5c6c0b372fafa441674bfd18, because it asserts the old F1
at 0.5 against reports that have since changed.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from src.models.train_global_model import select_features

RACES = ["Italy", "Abu Dhabi", "Monaco"]  # all held out of training
REPORTS = ROOT / "outputs" / "reports"
meta = json.loads((ROOT / "models/global/model_metadata.json").read_text())
assert set(RACES) <= set(meta["test_races"])

data = pd.read_csv(ROOT / "data/processed/2025/model_ready_all_tracks.csv")
X, _, _ = select_features(data)
data["score"] = joblib.load(ROOT / "models/global/pit_strategy_model.pkl").predict_proba(X)[:, 1]

# The saved F1 per race must come back out, or the scores in the demos are wrong.
saved_f1 = pd.read_csv(REPORTS / "race_level_model_metrics.csv").set_index("race_name").f1
for name in RACES:
    r = data[data.race_name == name]
    hit = ((r.score >= .5) & (r.will_pit_next_3_laps == 1)).sum()
    f1 = 2 * hit / ((r.score >= .5).sum() + r.will_pit_next_3_laps.sum())
    assert abs(f1 - saved_f1[name]) < 1e-6, (name, f1, saved_f1[name])


def ints(series, scale=1):
    return [None if pd.isna(v) else round(float(v) * scale) for v in series]


races = {}
for name in RACES:
    race = data[data.race_name == name]
    drivers = []
    for code, d in race.groupby("driver"):
        d = d.sort_values("lap_number")
        assert d.lap_number.is_unique
        drivers.append({
            "code": code, "team": d.team.iloc[0], "lap": ints(d.lap_number),
            "pos": ints(d.position), "tyre": "".join(d["compound"].str[0]),
            "life": ints(d.tyre_life), "score": ints(d.score, 100),
            "time": [None if pd.isna(v) else round(v, 1) for v in d.lap_time_seconds],
            "pit": ints(d.lap_number[d.pit_in_time.notna()]),
        })
    drivers.sort(key=lambda d: (-d["lap"][-1], d["pos"][-1] or 99))
    caution = race[race.safety_car_or_vsc_flag.astype(bool)].lap_number
    races[name] = {"laps": int(race.lap_number.max()), "drivers": drivers,
                   "caution": sorted({int(v) for v in caution})}

season = [{"race": n, "round": int(g.round_number.iloc[0]), "laps": len(g),
           "stops": int(g.pit_in_time.notna().sum())} for n, g in data.groupby("race_name")]
season.sort(key=lambda r: r["round"])
scores = pd.read_csv(REPORTS / "global_model_metrics.csv").set_index("model").loc[meta["best_model"]]
cal = pd.read_csv(REPORTS / "calibration_summary.csv").iloc[0]
out = {
    "totals": {"laps": len(data), "races": data.race_name.nunique(),
               "drivers": data.driver.nunique(), "stops": int(data.pit_in_time.notna().sum())},
    "season": season, "races": races,
    "model": {k: round(float(scores[k]), 3) for k in ["precision", "recall", "f1", "roc_auc"]},
    "cal": {"predicted": round(float(cal.mean_predicted_probability), 3),
            "observed": round(float(cal.observed_positive_rate), 3)},
    "curve": pd.read_csv(REPORTS / "calibration_curve.csv").round(3).values.tolist(),
    "raceF1": pd.read_csv(REPORTS / "race_level_model_metrics.csv")[["race_name", "f1"]].round(3).values.tolist(),
}
Path(__file__).with_name("data.js").write_text("window.DATA=" + json.dumps(out, separators=(",", ":")) + ";\n")
print(out["totals"], out["model"], out["cal"], {k: (v["laps"], len(v["drivers"])) for k, v in races.items()})
