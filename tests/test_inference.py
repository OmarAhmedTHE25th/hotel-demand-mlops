"""Unit tests for saved-artifact inference and CLI summary reporting."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.inference.predictor import (
    load_booking_dataframe,
    predict_adr,
    predict_cancellation,
    predict_cluster,
    run_prediction_cli,
)
from src.inference.reporting import show_project_summary
from src.preprocessing.pipeline import build_preprocessor


SAMPLE_BOOKING = {
    "LeadTime": 45,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "July",
    "ArrivalDateWeekNumber": 28,
    "ArrivalDateDayOfMonth": 14,
    "StaysInWeekendNights": 2,
    "StaysInWeekNights": 3,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "Agent": "9",
    "Company": None,
    "CustomerType": "Transient",
    "RequiredCarParkingSpaces": 0,
    "TotalOfSpecialRequests": 1,
}


def _make_training_frame(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n_rows):
        row = dict(SAMPLE_BOOKING)
        row["LeadTime"] = int(rng.integers(1, 200))
        row["Adults"] = int(rng.integers(1, 4))
        row["StaysInWeekNights"] = int(rng.integers(1, 5))
        row["MarketSegment"] = ["Online TA", "Direct", "Corporate"][i % 3]
        rows.append(row)
    return pd.DataFrame(rows)


def test_inference_regression_classification_and_clustering(tmp_path: Path) -> None:
    """Inference loads saved artifacts for all three tasks without retraining."""
    df = _make_training_frame(40)
    y_reg = 75.0 + 15.0 * df["Adults"] + 0.1 * df["LeadTime"]
    y_cls = (df["LeadTime"] > 100).astype(int)

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "artifacts_dir": str(artifacts_dir),
        "outputs_dir": str(tmp_path / "outputs"),
        "classification_use_adr": False,
        "log_transform_leadtime": True,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests",
        ],
    }

    # Save regression pipeline
    reg_pipe = Pipeline(
        [("preprocessor", build_preprocessor("regression", cfg)), ("model", Ridge())]
    )
    reg_pipe.fit(df, y_reg)
    joblib.dump(reg_pipe, artifacts_dir / "regression_best.joblib")

    # Save classification preprocessor + model
    cls_prep = build_preprocessor("classification", cfg)
    X_cls = cls_prep.fit_transform(df)
    cls_model = LogisticRegression(max_iter=500, random_state=42)
    cls_model.fit(X_cls, y_cls)
    joblib.dump(cls_prep, artifacts_dir / "preprocessor_classification.joblib")
    joblib.dump(cls_model, artifacts_dir / "model_classification_best.joblib")

    # Save clustering pipeline
    clu_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor("clustering", cfg)),
            ("model", KMeans(n_clusters=3, n_init=5, random_state=42)),
        ]
    )
    clu_pipe.fit(df)
    joblib.dump(clu_pipe, artifacts_dir / "clustering_best.joblib")

    booking_json = tmp_path / "booking.json"
    booking_json.write_text(json.dumps(SAMPLE_BOOKING), encoding="utf-8")

    # Direct predictor API
    reg_df = load_booking_dataframe("regression", str(booking_json), config=cfg)
    adr = predict_adr(reg_df, config=cfg)
    assert np.isfinite(adr)

    cls_df = load_booking_dataframe("classification", str(booking_json), config=cfg)
    cls_out = predict_cancellation(cls_df, config=cfg)
    assert cls_out["predicted_class"] in (0, 1)
    assert cls_out["label"] in ("Canceled", "Not Canceled")
    assert 0.0 <= cls_out["cancel_probability"] <= 1.0

    clu_df = load_booking_dataframe("clustering", str(booking_json), config=cfg)
    clu_out = predict_cluster(clu_df, config=cfg)
    assert clu_out["cluster"] in (0, 1, 2)

    # CLI runner wrapper
    assert run_prediction_cli("regression", str(booking_json), config=cfg)["task"] == "regression"
    assert run_prediction_cli("classification", str(booking_json), config=cfg)["task"] == "classification"
    assert run_prediction_cli("clustering", str(booking_json), config=cfg)["task"] == "clustering"


def test_summary_reports_available_outputs_and_artifacts(tmp_path: Path) -> None:
    """Summary command displays available CSV/JSON results and artifact readiness."""
    out_dir = tmp_path / "outputs"
    (out_dir / "classification").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"model": ["xgboost_tuned"], "roc_auc": [0.8934]}).to_csv(
        out_dir / "classification" / "classification_all_models_comparison.csv",
        index=False,
    )
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "regression_best.joblib").write_bytes(b"placeholder")

    cfg = {"outputs_dir": str(out_dir), "artifacts_dir": str(art_dir)}
    report = show_project_summary(task="all", config=cfg)
    assert "classification_all_models_comparison.csv" in report["displayed"]["classification"]
    assert report["artifacts"]["regression_best.joblib"] is True
    assert report["artifacts"]["model_classification_best.joblib"] is False
