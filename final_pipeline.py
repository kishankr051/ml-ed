"""Final event-driven congestion response pipeline.

This script packages the validated notebook workflow into one runnable path:

raw events
-> feature engineering
-> CatBoost raw closure score
-> Platt-calibrated closure probability
-> calibrated risk band
-> operational complexity
-> response recommendations

Modification note:
The downstream engine uses `closure_probability`, the calibrated probability.
`closure_probability_raw` is retained only for diagnostics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


FEATURES = [
    "event_type",
    "event_cause_clean",
    "priority",
    "corridor",
    "police_station",
    "zone",
    "junction",
    "latitude",
    "longitude",
    "hour",
    "day_of_week",
    "is_peak_hour",
    "is_weekend",
]

CATEGORICAL_FEATURES = [
    "event_type",
    "event_cause_clean",
    "priority",
    "corridor",
    "police_station",
    "zone",
    "junction",
]

CORRIDOR_IMPORTANCE = {
    "Non-corridor": 0,
    "Magadi Road": 0.5,
    "Bannerghata Road": 0.5,
    "Varthur Road": 0.5,
    "West of Chord Road": 0.5,
    "Hennur Main Road": 0.5,
    "Mysore Road": 1.0,
    "Tumkur Road": 1.0,
    "Hosur Road": 1.0,
    "Old Madras Road": 1.0,
    "Bellary Road 1": 1.0,
    "Bellary Road 2": 1.0,
    "IRR(Thanisandra road)": 1.0,
    "ORR North 1": 1.5,
    "ORR North 2": 1.5,
    "ORR East 1": 1.5,
    "ORR East 2": 1.5,
    "ORR West 1": 1.5,
    "Airport New South Road": 1.5,
    "Old Airport Road": 1.5,
    "CBD 1": 1.5,
    "CBD 2": 1.5,
}

IMPORTANCE_TO_LEVEL = {
    0: 0,
    0.5: 1,
    1.0: 2,
    1.5: 3,
}

COMPLEXITY_MAP = {
    "vehicle_breakdown": 1,
    "pot_holes": 1,
    "debris": 1,
    "accident": 2,
    "fog": 2,
    "road_conditions": 2,
    "water_logging": 2,
    "congestion": 3,
    "tree_fall": 3,
    "construction": 3,
    "others": 3,
    "procession": 4,
    "public_event": 4,
    "protest": 5,
    "vip_movement": 5,
}

RESPONSE_LEVEL_BANDS = {
    "L1": (2, 5),
    "L2": (5, 15),
    "L3": (15, 40),
    "L4": (40, 80),
}


def clean_event_cause(series: pd.Series) -> pd.Series:
    alias_map = {
        "fog / low visibility": "fog",
        "debris": "debris",
    }
    return series.astype(str).str.lower().str.strip().replace(alias_map)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "event_cause" not in df.columns:
        raise ValueError("Input data must contain event_cause.")
    if "start_datetime" not in df.columns:
        raise ValueError("Input data must contain start_datetime.")

    df["event_cause_clean"] = clean_event_cause(df["event_cause"])
    df = df[df["event_cause_clean"] != "test_demo"].copy()

    df["start_datetime"] = pd.to_datetime(
        df["start_datetime"],
        errors="coerce",
        utc=True,
    )

    df["hour"] = df["start_datetime"].dt.hour
    df["day_of_week"] = df["start_datetime"].dt.dayofweek
    df["is_peak_hour"] = np.where(
        df["hour"].between(8, 10) | df["hour"].between(17, 20),
        1,
        0,
    )
    df["is_weekend"] = np.where(df["day_of_week"].isin([5, 6]), 1, 0)

    df["corridor"] = df["corridor"].fillna("Non-corridor")
    df["corridor_importance"] = (
        df["corridor"].map(CORRIDOR_IMPORTANCE).fillna(0)
    )
    df["corridor_level"] = (
        df["corridor_importance"].map(IMPORTANCE_TO_LEVEL).fillna(0).astype(int)
    )

    df["base_complexity"] = df["event_cause_clean"].map(COMPLEXITY_MAP).fillna(3)
    df["peak_modifier"] = df["is_peak_hour"]
    df["complexity_score"] = (
        df["base_complexity"] + df["peak_modifier"] + df["corridor_importance"]
    )
    df["complexity"] = (
        np.floor(df["complexity_score"] + 0.5).clip(1, 5).astype(int)
    )

    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)

    return df


def closure_risk(probability: float) -> str:
    """Map calibrated closure probability to final validated risk bands."""
    if probability < 0.05:
        return "Low"
    if probability < 0.15:
        return "Medium"
    if probability < 0.35:
        return "High"
    return "Critical"


def response_level(risk: str, complexity: int) -> str:
    if risk == "Low":
        return "L1" if complexity <= 2 else "L2"

    if risk == "Medium":
        return "L2" if complexity <= 3 else "L3"

    if risk == "High":
        if complexity <= 2:
            return "L2"
        if complexity == 3:
            return "L3"
        return "L4"

    if complexity <= 2:
        return "L3"
    return "L4"


def estimate_officers(level: str, corridor_level: int) -> int:
    low, high = RESPONSE_LEVEL_BANDS[level]
    fraction = corridor_level / 3
    return round(low + (high - low) * fraction)


def barricade_strategy(level: str) -> str:
    if level == "L1":
        return "Warning signs only"
    if level == "L2":
        return "Temporary barricades"
    if level == "L3":
        return "Multiple barricades with traffic control"
    return "Full road barricading and diversion setup"


def diversion_recommendation(corridor_level: int, level: str) -> str:
    if level == "L1":
        return "No diversion required"

    if level == "L4":
        if corridor_level >= 2:
            return "Divert via parallel arterial corridors"
        return "Divert via major city roads"

    if level == "L3":
        if corridor_level >= 2:
            return "Divert via internal city roads"
        return "Localized diversion with traffic control"

    return "Local street diversion"


def predict_dataframe(
    events: pd.DataFrame,
    model_path: Path,
    calibrator_path: Path,
) -> pd.DataFrame:
    """Score raw event rows and return operational recommendations.

    Modification note:
    This helper was added for the Streamlit demo so the UI and CLI share the
    same validated pipeline logic.
    """
    df = events.copy()
    df = add_features(df)

    model = CatBoostClassifier()
    model.load_model(model_path)
    calibrator = joblib.load(calibrator_path)

    x_all = df[FEATURES].copy()
    df["closure_probability_raw"] = model.predict_proba(x_all)[:, 1]
    df["closure_probability"] = calibrator.predict_proba(
        df["closure_probability_raw"].to_numpy().reshape(-1, 1)
    )[:, 1]

    df["closure_risk"] = df["closure_probability"].apply(closure_risk)
    df["response_level"] = df.apply(
        lambda row: response_level(row["closure_risk"], int(row["complexity"])),
        axis=1,
    )
    df["officer_count"] = df.apply(
        lambda row: estimate_officers(
            row["response_level"],
            int(row["corridor_level"]),
        ),
        axis=1,
    )
    df["barricade_strategy"] = df["response_level"].apply(barricade_strategy)
    df["diversion_recommendation"] = df.apply(
        lambda row: diversion_recommendation(
            int(row["corridor_level"]),
            row["response_level"],
        ),
        axis=1,
    )

    final_cols = [
        "event_type",
        "event_cause_clean",
        "priority",
        "corridor",
        "police_station",
        "closure_probability_raw",
        "closure_probability",
        "closure_risk",
        "complexity",
        "corridor_level",
        "response_level",
        "officer_count",
        "barricade_strategy",
        "diversion_recommendation",
    ]

    output = df[final_cols].copy()
    return output


def run_pipeline(
    input_csv: Path,
    output_csv: Path,
    model_path: Path,
    calibrator_path: Path,
) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    output = predict_dataframe(df, model_path, calibrator_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the final event-driven congestion response pipeline."
    )
    project_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "raw" / "events.csv",
        help="Raw event CSV path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "outputs" / "final_pipeline_output.csv",
        help="Output recommendation CSV path.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "models" / "closure_predictor.cbm",
        help="Trained CatBoost model path.",
    )
    parser.add_argument(
        "--calibrator",
        type=Path,
        default=project_root / "models" / "calibrator.pkl",
        help="Trained Platt calibrator path.",
    )
    args = parser.parse_args()

    output = run_pipeline(args.input, args.output, args.model, args.calibrator)

    print(f"Saved: {args.output}")
    print(f"Rows: {len(output)}")
    print("\nClosure risk distribution:")
    print(output["closure_risk"].value_counts())
    print("\nResponse level distribution:")
    print(output["response_level"].value_counts())


if __name__ == "__main__":
    main()
