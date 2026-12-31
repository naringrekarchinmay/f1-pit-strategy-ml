"""Page 4: Model Predictions — pit-window predictions and race-level performance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.express as px
import streamlit as st

from _night import RED, YELLOW, chart, deck, facts, replay
from _shared import (
    REPORTS_DIR,
    load_metadata,
    load_model,
    load_model_ready,
    safe_read_csv,
)

model = load_model()
data = load_model_ready()
meta = load_metadata()

if model is None or data.empty:
    st.info(
        "Trained model or model-ready dataset not found.\n\n"
        "Run:\n"
        "`python src/features/build_features.py --year 2025 --target-window 3`\n\n"
        "`python src/models/train_global_model.py`"
    )
    st.stop()

features = meta.get("features", [])
alert = meta.get("alert_threshold", 0.5)
races = sorted(data["race_name"].dropna().unique())
# The home page's season chart leaves its pick in session state.
if st.session_state.get("race") not in races:
    st.session_state["race"] = "Abu Dhabi" if "Abu Dhabi" in races else races[0]
with st.container(key="stage"):
    left, right = st.columns([3, 1])
    left.title("Race replay")
    race = right.selectbox("Race", races, key="race")
race_df = data[data["race_name"] == race].copy()

# Rebuild the feature matrix the same way training did.
try:
    from src.models.train_global_model import select_features

    X_all, _, _ = select_features(data)
    # The model also knows tyres that were not used this season, such as full wets.
    X_all = X_all.reindex(columns=features, fill_value=0)
    mask = (data["race_name"] == race).reset_index(drop=True)
    X_race = X_all[mask.values]
    proba = model.predict_proba(X_race)[:, 1]
    pred = (proba >= alert).astype(int)
    race_df = race_df.reset_index(drop=True)
    race_df["pit_probability"] = proba
    race_df["pit_chance"] = proba * 100
    race_df["predicted_pit"] = pred
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not score this race: {exc}")
    st.stop()

replay(race, race_df, alert)

with deck():
    if race in meta.get("test_races", []):
        st.write(f"**{race} was held out of training in every season**, so these pit chances are a fair test.")
    else:
        st.write(f"**{race} was used to train the model**, so this is not an out-of-sample test.")
    st.caption(f"Model: {meta.get('best_model', 'n/a')} · target `will_pit_next_3_laps` · "
               f"{meta.get('validation', '')}")

    st.subheader("Compare drivers")
    drivers = sorted(race_df["driver"].dropna().unique())
    sel = st.multiselect("Drivers", drivers, default=drivers[:4])
    if sel:
        fig = px.line(
            race_df[race_df["driver"].isin(sel)],
            x="lap_number", y="pit_chance", color="driver",
            labels={"pit_chance": "Chance of a stop (%)", "lap_number": "Lap"},
        )
        chart(fig.update_yaxes(rangemode="tozero"))

    st.subheader("Actual vs predicted pit windows")
    if "will_pit_next_3_laps" in race_df:
        cm = race_df.groupby(["will_pit_next_3_laps", "predicted_pit"]).size().reset_index(name="count")
        cm["actual"] = cm["will_pit_next_3_laps"].map({0: "No stop followed", 1: "Stop within 3 laps"})
        cm["model"] = cm["predicted_pit"].map({0: "No alert", 1: "Alert"})
        chart(px.bar(
            cm, x="actual", y="count", color="model", barmode="group", text="count",
            color_discrete_map={"No alert": "#5871B8", "Alert": RED},
            labels={"actual": "", "count": "Laps", "model": ""},
        ))

    st.subheader("Driver-level prediction table")
    cols = [c for c in ["driver", "lap_number", "compound", "tyre_life", "pit_probability",
                        "predicted_pit", "will_pit_next_3_laps"] if c in race_df.columns]
    st.dataframe(race_df[cols].sort_values(["driver", "lap_number"]), use_container_width=True, hide_index=True)

    st.subheader("Race-level model performance (held-out test races)")
    race_metrics = safe_read_csv(str(REPORTS_DIR / "race_level_model_metrics.csv"))
    if race_metrics.empty:
        st.info("No race-level metrics file found.")
    else:
        st.dataframe(race_metrics, use_container_width=True, hide_index=True)
        st.caption("Metrics are reported only for races held out of training (race-aware split).")

    st.subheader("Decision threshold (held-out test races)")
    thresholds = safe_read_csv(str(REPORTS_DIR / "threshold_test_by_race.csv"))
    if thresholds.empty:
        st.info("No threshold file found. Run `python src/models/evaluate_thresholds.py`.")
    else:
        st.dataframe(
            thresholds[["race_name", "threshold_choice", "threshold", "precision", "recall", "f1"]]
            .sort_values(["race_name", "threshold"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "The chosen threshold maximises F1 on out-of-fold predictions from training races only. "
            f"The charts above alert at {alert:.1%}. That line was picked on the training races to cut false "
            "alerts while still warning of two thirds of the stops."
        )

    st.subheader("Calibration (held-out test races)")
    curve = safe_read_csv(str(REPORTS_DIR / "calibration_curve.csv"))
    summary = safe_read_csv(str(REPORTS_DIR / "calibration_summary.csv"))
    if curve.empty or summary.empty:
        st.info("No calibration files found. Run `python src/models/evaluate_thresholds.py`.")
    else:
        row = summary.iloc[0]
        facts({
            "Brier score": f"{row['brier']:.3f}",
            "Brier, constant rate": f"{row['brier_constant_training_rate']:.3f}",
            "Mean predicted": f"{row['mean_predicted_probability']:.1%}",
            "Observed pit rate": f"{row['observed_positive_rate']:.1%}",
        })
        fig = px.line(
            curve, x="mean_predicted", y="observed_rate", markers=True, hover_data=["n_laps"],
            range_x=[0, 0.8], range_y=[0, 0.8],
            labels={"mean_predicted": "Mean predicted probability", "observed_rate": "Observed pit rate"},
        )
        fig.add_shape(type="line", x0=0, y0=0, x1=0.8, y1=0.8, line=dict(dash="dash", color="#A9B7DA"))
        fig.update_traces(line_color=YELLOW)
        chart(fig)
        st.caption(
            "Lower Brier scores are better. The dashed line is perfect calibration. These are the 17 held-out "
            "races from 2023 to 2025. High chances run too high: values above 30% (5% of laps) averaged 40%, "
            "and a stop followed 34% of the time. Over the last 5 laps the average chance was 2.4%, and a "
            "stop followed 0.9% of the time."
        )

    st.caption("Predictions are exploratory/educational, not professional strategy advice.")
