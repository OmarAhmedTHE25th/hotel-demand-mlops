"""Inference helpers that load saved artifacts without retraining."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from src.data.loader import load_config
from src.features.feature_sets import (
    CLASSIFICATION_FEATURES,
    CLUSTERING_FEATURES,
    REGRESSION_FEATURES,
    get_features,
)
from src.preprocessing.pipeline import (
    HIGH_CARDINALITY_CATEGORICALS,
    LOW_CARDINALITY_CATEGORICALS,
)


CATEGORICAL_COLUMNS = set(LOW_CARDINALITY_CATEGORICALS + HIGH_CARDINALITY_CATEGORICALS)

TASK_INPUT_FIELDS = {
    "regression": list(REGRESSION_FEATURES),
    "classification": list(CLASSIFICATION_FEATURES),
    "clustering": list(CLUSTERING_FEATURES),
}


def _coerce_booking_dict(
    raw_booking: Dict[str, Any], input_fields: list[str]
) -> Dict[str, Any]:
    """Validate and coerce raw booking field values to string/float/NaN."""
    booking: Dict[str, Any] = {}
    for feature in input_fields:
        value = raw_booking.get(feature)
        if value is None or value == "":
            booking[feature] = np.nan
        elif feature in CATEGORICAL_COLUMNS:
            booking[feature] = str(value)
        else:
            try:
                booking[feature] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{feature} must be a number or null.") from error
    return booking


def load_booking_dataframe(
    task: str,
    json_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Load one raw booking from a JSON file or interactive CLI prompts."""
    if config is None:
        config = load_config()
    if task not in TASK_INPUT_FIELDS:
        raise ValueError(
            f"Unsupported inference task {task!r}; expected regression, classification, or clustering."
        )

    required_features = get_features(task, config)
    input_fields = list(TASK_INPUT_FIELDS[task])
    if task == "classification" and config.get("classification_use_adr", False):
        if "ADR" not in input_fields:
            input_fields.append("ADR")

    if json_path:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("The prediction JSON file must contain one booking object.")
        missing = [f for f in required_features if f not in payload]
        if missing:
            raise ValueError(f"Prediction JSON is missing required fields for {task}: {missing}")
        raw_booking = {f: payload.get(f) for f in input_fields}
    else:
        raw_booking = {}
        print(f"Enter booking attributes for {task} prediction (leave blank for missing):")
        for feature in input_fields:
            raw_booking[feature] = input(f"{feature}: ").strip()

    booking = _coerce_booking_dict(raw_booking, input_fields)
    if not set(required_features).issubset(booking):
        raise ValueError("Prediction input does not contain all configured model fields.")
    return pd.DataFrame([booking])


def predict_adr(
    booking_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> float:
    """Predict ADR using the saved regression pipeline artifact."""
    if config is None:
        config = load_config()
    artifact = Path(config.get("artifacts_dir", "artifacts")) / "regression_best.joblib"
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Selected regression pipeline not found: {artifact}. "
            "Run 'python main.py train --task regression' and 'python main.py tune --task regression' first."
        )
    pipeline = joblib.load(artifact)
    return float(pipeline.predict(booking_df)[0])


def predict_cancellation(
    booking_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict IsCanceled class and probability using saved classification artifacts."""
    if config is None:
        config = load_config()
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    preprocessor_path = artifacts_dir / "preprocessor_classification.joblib"
    model_path = artifacts_dir / "model_classification_best.joblib"

    if not preprocessor_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(
            f"Saved classification artifacts not found ({preprocessor_path}, {model_path}). "
            "Run 'python main.py train --task classification', 'tune', and 'evaluate' first."
        )

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    transformed = preprocessor.transform(booking_df)
    predicted_class = int(model.predict(transformed)[0])
    probability: Optional[float] = None
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(transformed)[0, 1])

    return {
        "predicted_class": predicted_class,
        "label": "Canceled" if predicted_class == 1 else "Not Canceled",
        "cancel_probability": probability,
    }


def predict_cluster(
    booking_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assign a booking to a customer segment using the saved clustering pipeline."""
    if config is None:
        config = load_config()
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    artifact = artifacts_dir / "clustering_best.joblib"
    if not artifact.is_file():
        artifact = artifacts_dir / "clustering_kmeans_baseline.joblib"
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Saved clustering pipeline not found in {artifacts_dir}. "
            "Run 'python main.py cluster --algorithm all --optimize' first."
        )
    pipeline = joblib.load(artifact)
    cluster_id = int(pipeline.predict(booking_df)[0])
    return {"cluster": cluster_id, "artifact": str(artifact)}


def run_prediction_cli(
    task: str,
    json_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute CLI prediction for regression, classification, or clustering."""
    if config is None:
        config = load_config()
    booking_df = load_booking_dataframe(task=task, json_path=json_path, config=config)

    if task == "regression":
        adr = predict_adr(booking_df, config=config)
        print(f"Predicted ADR: {adr:.2f}")
        return {"task": "regression", "predicted_adr": adr}

    if task == "classification":
        result = predict_cancellation(booking_df, config=config)
        prob_str = (
            f" (cancellation probability: {result['cancel_probability']:.4f})"
            if result["cancel_probability"] is not None
            else ""
        )
        print(f"Predicted IsCanceled: {result['predicted_class']} — {result['label']}{prob_str}")
        return {"task": "classification", **result}

    if task == "clustering":
        result = predict_cluster(booking_df, config=config)
        print(f"Assigned Customer Cluster: {result['cluster']} (via {result['artifact']})")
        return {"task": "clustering", **result}

    raise ValueError(f"Unsupported task: {task}")
