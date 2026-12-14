"""Streamlit demo for the event-driven congestion response system."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import pandas as pd
import streamlit as st

from final_pipeline import CORRIDOR_IMPORTANCE, predict_dataframe


APP_DIR = Path(__file__).resolve().parent


def find_artifact(name: str) -> Path:
    """Find model artifacts in deployable or local development locations."""
    candidates = [
        APP_DIR / "models" / name,
        APP_DIR.parent / "models" / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {name}. Expected it in ./models or ../models."
    )


@st.cache_resource
def artifact_paths() -> tuple[Path, Path]:
    return (
        find_artifact("closure_predictor.cbm"),
        find_artifact("calibrator.pkl"),
    )


def score_events(events: pd.DataFrame) -> pd.DataFrame:
    model_path, calibrator_path = artifact_paths()
    return predict_dataframe(events, model_path, calibrator_path)


def metric_card(label: str, value: object) -> None:
    st.metric(label, value)


st.set_page_config(
    page_title="Congestion Response Demo",
    page_icon="🚦",
    layout="wide",
)

st.title("Event-Driven Congestion Response Demo")
st.caption(
    "Predicts calibrated road-closure likelihood and combines it with operational "
    "complexity to recommend response levels, officers, barricading, and diversion."
)

with st.sidebar:
    st.header("Model Contract")
    st.write("Uses calibrated `closure_probability` for all decisions.")
    st.write("Keeps `closure_probability_raw` only for diagnostics.")
    st.divider()
    st.write("Final risk bands:")
    st.code(
        "Low      < 0.05\n"
        "Medium   0.05 - 0.15\n"
        "High     0.15 - 0.35\n"
        "Critical >= 0.35",
        language="text",
    )

tab_single, tab_batch, tab_about = st.tabs(
    ["Single Event", "Batch CSV", "About"]
)

with tab_single:
    st.subheader("Score One Event")

    c1, c2, c3 = st.columns(3)

    with c1:
        event_type = st.selectbox("Event Type", ["unplanned", "planned"])
        event_cause = st.selectbox(
            "Event Cause",
            [
                "vehicle_breakdown",
                "accident",
                "water_logging",
                "construction",
                "tree_fall",
                "congestion",
                "procession",
                "public_event",
                "vip_movement",
                "protest",
                "pot_holes",
                "road_conditions",
                "debris",
                "fog",
                "others",
            ],
        )
        priority = st.selectbox("Priority", ["High", "Low"])

    with c2:
        corridor = st.selectbox(
            "Corridor",
            sorted(CORRIDOR_IMPORTANCE.keys()),
            index=sorted(CORRIDOR_IMPORTANCE.keys()).index("Non-corridor"),
        )
        police_station = st.text_input("Police Station", "Peenya")
        zone = st.text_input("Zone", "Unknown")
        junction = st.text_input("Junction", "Unknown")

    with c3:
        latitude = st.number_input("Latitude", value=12.9716, format="%.6f")
        longitude = st.number_input("Longitude", value=77.5946, format="%.6f")
        event_date = st.date_input("Event Date", value=date(2024, 3, 7))
        event_time = st.time_input("Event Time", value=time(17, 30))

    if st.button("Generate Recommendation", type="primary"):
        start_datetime = (
            f"{event_date.isoformat()} {event_time.strftime('%H:%M:%S')}+00"
        )
        raw_event = pd.DataFrame(
            [
                {
                    "event_type": event_type,
                    "event_cause": event_cause,
                    "priority": priority,
                    "corridor": corridor,
                    "police_station": police_station,
                    "zone": zone,
                    "junction": junction,
                    "latitude": latitude,
                    "longitude": longitude,
                    "start_datetime": start_datetime,
                }
            ]
        )

        try:
            result = score_events(raw_event)
        except Exception as exc:  # Streamlit should show model setup issues.
            st.error(f"Scoring failed: {exc}")
        else:
            row = result.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                metric_card(
                    "Closure Probability",
                    f"{row['closure_probability']:.1%}",
                )
            with m2:
                metric_card("Risk", row["closure_risk"])
            with m3:
                metric_card("Response", row["response_level"])
            with m4:
                metric_card("Officers", int(row["officer_count"]))

            st.dataframe(result, use_container_width=True, hide_index=True)

            st.write("**Barricade Strategy:**", row["barricade_strategy"])
            st.write("**Diversion Recommendation:**", row["diversion_recommendation"])

with tab_batch:
    st.subheader("Score A CSV")
    st.write(
        "Upload a CSV with raw event columns such as `event_type`, `event_cause`, "
        "`priority`, `corridor`, `police_station`, `latitude`, `longitude`, and "
        "`start_datetime`."
    )

    uploaded = st.file_uploader("Upload raw events CSV", type=["csv"])

    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        st.write("Input preview")
        st.dataframe(raw.head(20), use_container_width=True)

        if st.button("Score Uploaded CSV", type="primary"):
            try:
                scored = score_events(raw)
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")
            else:
                st.success(f"Scored {len(scored)} rows.")

                c1, c2 = st.columns(2)
                with c1:
                    st.write("Closure Risk Distribution")
                    st.dataframe(
                        scored["closure_risk"]
                        .value_counts()
                        .rename_axis("closure_risk")
                        .reset_index(name="records"),
                        use_container_width=True,
                        hide_index=True,
                    )
                with c2:
                    st.write("Response Level Distribution")
                    st.dataframe(
                        scored["response_level"]
                        .value_counts()
                        .rename_axis("response_level")
                        .reset_index(name="records"),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.write("Scored output")
                st.dataframe(scored.head(100), use_container_width=True)

                csv = scored.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download scored CSV",
                    csv,
                    "scored_events.csv",
                    "text/csv",
                )

with tab_about:
    st.subheader("What This System Does")
    st.write(
        "The system predicts road-closure likelihood using a CatBoost model, "
        "calibrates that probability with Platt scaling, then combines it with "
        "an operational complexity layer to generate response recommendations."
    )

    st.subheader("What It Does Not Claim")
    st.write(
        "It does not directly predict manpower, barricades, or diversion routes "
        "from historical labels. Those labels are not present in the dataset. "
        "Instead, it provides explainable decision-support recommendations."
    )

    st.subheader("Final Pipeline")
    st.code(
        "Raw event\n"
        "-> Feature engineering\n"
        "-> CatBoost raw score\n"
        "-> Platt-calibrated probability\n"
        "-> Closure risk band\n"
        "-> Operational complexity\n"
        "-> Response recommendations",
        language="text",
    )
