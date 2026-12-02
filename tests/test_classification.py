import json
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from src.classification.evaluate import compute_classification_metrics
from src.classification.models import get_baseline_models
from src.classification.select_and_test import evaluate_final_classification
from src.classification.train import train_baseline_classification
from src.preprocessing.pipeline import build_preprocessor
from src.tuning.classification import tune_classification

def test_compute_classification_metrics_standard():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8])
    
    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics

def test_compute_classification_metrics_zero_division():
    # Case where precision/recall might have zero division
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([0, 0, 0, 0])
    
    metrics = compute_classification_metrics(y_true, y_pred)
    
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    
    y_true_zero = np.array([0, 0, 0, 0])
    y_pred_one = np.array([1, 1, 1, 1])
    metrics_zero = compute_classification_metrics(y_true_zero, y_pred_one)
    assert metrics_zero["precision"] == 0.0
    assert metrics_zero["recall"] == 0.0

def test_model_pipeline_output_dimensions():
    # Create dummy data
    data = pd.DataFrame({
        "LeadTime": [10, 20, 30, 40],
        "ArrivalDateMonth": ["July", "July", "August", "August"],
        "ArrivalDateYear": [2015, 2015, 2015, 2015],
        "ArrivalDateWeekNumber": [27, 27, 27, 27],
        "ArrivalDateDayOfMonth": [1, 1, 1, 1],
        "StaysInWeekendNights": [0, 0, 0, 0],
        "StaysInWeekNights": [2, 2, 2, 2],
        "Adults": [2, 2, 2, 2],
        "Children": [0, 0, 0, 0],
        "Babies": [0, 0, 0, 0],
        "Meal": ["BB", "BB", "BB", "BB"],
        "Country": ["PRT", "PRT", "PRT", "PRT"],
        "MarketSegment": ["Direct", "Direct", "Direct", "Direct"],
        "DistributionChannel": ["Direct", "Direct", "Direct", "Direct"],
        "IsRepeatedGuest": [0, 0, 0, 0],
        "PreviousCancellations": [0, 0, 0, 0],
        "PreviousBookingsNotCanceled": [0, 0, 0, 0],
        "ReservedRoomType": ["C", "C", "C", "C"],
        "AssignedRoomType": ["C", "C", "C", "C"],
        "BookingChanges": [3, 4, 3, 4],
        "DepositType": ["No Deposit", "No Deposit", "No Deposit", "No Deposit"],
        "Agent": ["NULL", "NULL", "NULL", "NULL"],
        "Company": ["NULL", "NULL", "NULL", "NULL"],
        "DaysInWaitingList": [0, 0, 0, 0],
        "CustomerType": ["Transient", "Transient", "Transient", "Transient"],
        "RequiredCarParkingSpaces": [0, 0, 0, 0],
        "TotalOfSpecialRequests": [0, 0, 0, 0],
        "ReservationStatus": ["Check-Out", "Check-Out", "Check-Out", "Check-Out"],
        "ReservationStatusDate": ["2015-07-03", "2015-07-03", "2015-07-03", "2015-07-03"],
        "IsCanceled": [0, 0, 1, 1]
    })
    
    config = {"classification_use_adr": False}
    from src.features.feature_sets import get_features
    X = data[get_features("classification", config)]
    y = data["IsCanceled"]
    
    preprocessor = build_preprocessor("classification", config)
    X_trans = preprocessor.fit_transform(X)
    
    models = get_baseline_models(random_seed=42)
    
    for name, model in models.items():
        model.fit(X_trans, y)
        y_pred = model.predict(X_trans)
        assert y_pred.shape == (4,)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_trans)
            assert y_prob.shape == (4, 2)


def _make_synthetic_cleaned_dataset(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    """Create a small, realistic H2-schema cleaned dataframe for isolated tests."""
    rng = np.random.default_rng(seed)
    lead_time = rng.integers(0, 300, size=n_rows)
    deposit = np.where(lead_time > 180, "Non Refund", "No Deposit")
    is_canceled = ((lead_time > 150) ^ (rng.random(n_rows) < 0.25)).astype(int)
    return pd.DataFrame({
        "LeadTime": lead_time,
        "ArrivalDateYear": rng.choice([2015, 2016, 2017], size=n_rows),
        "ArrivalDateMonth": rng.choice(["July", "August", "September"], size=n_rows),
        "ArrivalDateWeekNumber": rng.integers(27, 40, size=n_rows),
        "ArrivalDateDayOfMonth": rng.integers(1, 29, size=n_rows),
        "StaysInWeekendNights": rng.integers(0, 3, size=n_rows),
        "StaysInWeekNights": rng.integers(1, 5, size=n_rows),
        "Adults": rng.integers(1, 4, size=n_rows),
        "Children": rng.choice([0.0, 1.0], size=n_rows),
        "Babies": np.zeros(n_rows, dtype=int),
        "Meal": rng.choice(["BB", "HB", "SC"], size=n_rows),
        "Country": rng.choice(["PRT", "FRA", "DEU", "GBR"], size=n_rows),
        "MarketSegment": rng.choice(["Online TA", "Direct", "Offline TA/TO"], size=n_rows),
        "DistributionChannel": rng.choice(["TA/TO", "Direct"], size=n_rows),
        "IsRepeatedGuest": rng.choice([0, 1], size=n_rows),
        "PreviousCancellations": rng.integers(0, 2, size=n_rows),
        "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
        "ReservedRoomType": rng.choice(["A", "B", "D"], size=n_rows),
        "AssignedRoomType": rng.choice(["A", "B", "D"], size=n_rows),
        "BookingChanges": rng.integers(0, 2, size=n_rows),
        "DepositType": deposit,
        "Agent": rng.choice(["9", "14", np.nan], size=n_rows),
        "Company": rng.choice(["40", np.nan], size=n_rows),
        "DaysInWaitingList": np.zeros(n_rows, dtype=int),
        "CustomerType": rng.choice(["Transient", "Transient-Party"], size=n_rows),
        "ADR": rng.uniform(60.0, 200.0, size=n_rows).round(2),
        "RequiredCarParkingSpaces": rng.choice([0, 1], size=n_rows),
        "TotalOfSpecialRequests": rng.integers(0, 3, size=n_rows),
        "ReservationStatus": np.where(is_canceled == 1, "Canceled", "Check-Out"),
        "ReservationStatusDate": ["2016-08-01"] * n_rows,
        "IsCanceled": is_canceled,
    })


def _make_tmp_config(tmp_path) -> dict:
    data_path = tmp_path / "H2_clean.csv"
    _make_synthetic_cleaned_dataset().to_csv(data_path, index=False)
    return {
        "cleaned_data_path": str(data_path),
        "splits_dir": str(tmp_path / "splits"),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "outputs_dir": str(tmp_path / "outputs"),
        "classification_use_adr": False,
        "log_transform_leadtime": True,
        "random_seed": 42,
        "val_size": 0.15,
        "test_size": 0.15,
    }


def test_tune_and_evaluate_final_classification(tmp_path):
    cfg = _make_tmp_config(tmp_path)
    out_dir = tmp_path / "outputs" / "classification"
    art_dir = tmp_path / "artifacts"

    base_df = train_baseline_classification(config=cfg, save_artifacts=True)
    assert {"cv_f1", "fit_seconds"}.issubset(base_df.columns)
    assert (base_df["fit_seconds"] >= 0).all()
    assert (out_dir / "classification_baseline_metrics.csv").is_file()

    tuned_df = tune_classification(config=cfg, n_trials=1)
    assert {"cv_f1", "fit_seconds"}.issubset(tuned_df.columns)
    assert (tuned_df["fit_seconds"] >= 0).all()
    assert (out_dir / "classification_tuned_metrics.csv").is_file()
    assert (out_dir / "classification_best_params.json").is_file()

    best_params = json.loads((out_dir / "classification_best_params.json").read_text(encoding="utf-8"))
    for model_name in ("logistic_regression", "random_forest", "xgboost"):
        assert model_name in best_params
        assert (out_dir / f"cm_{model_name}_tuned.png").is_file()
        assert (out_dir / f"roc_{model_name}_tuned.png").is_file()
        assert (out_dir / f"pr_{model_name}_tuned.png").is_file()
        assert (art_dir / f"model_classification_{model_name}_tuned.joblib").is_file()

    test_df = evaluate_final_classification(config=cfg)
    assert len(test_df) == 1
    assert (out_dir / "classification_all_models_comparison.csv").is_file()
    assert (out_dir / "classification_final_test_metrics.csv").is_file()
    assert (art_dir / "model_classification_best.joblib").is_file()

    best_row_name = test_df.index[0].removesuffix("_final_test")
    assert (out_dir / f"cm_{best_row_name}_test.png").is_file()
    assert (out_dir / f"roc_{best_row_name}_test.png").is_file()
    assert (out_dir / f"pr_{best_row_name}_test.png").is_file()


def test_evaluate_final_classification_tie_breaker(tmp_path):
    cfg = _make_tmp_config(tmp_path)
    out_dir = tmp_path / "outputs" / "classification"
    art_dir = tmp_path / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Fit and save a preprocessor and two dummy models under known names
    data = pd.read_csv(cfg["cleaned_data_path"])
    from src.preprocessing.splits import split_classification

    X_train, _, _, y_train, _, _ = split_classification(data, cfg)
    preprocessor = build_preprocessor("classification", cfg)
    X_train_trans = preprocessor.fit_transform(X_train)
    joblib.dump(preprocessor, art_dir / "preprocessor_classification.joblib")

    for model_tag in ("model_a_baseline", "model_b_tuned"):
        clf = LogisticRegression(max_iter=200, random_state=42).fit(X_train_trans, y_train)
        joblib.dump(clf, art_dir / f"model_classification_{model_tag}.joblib")

    # Identical rounded roc_auc; model_b_tuned wins on pr_auc tie-breaker
    pd.DataFrame(
        {
            "accuracy": [0.80],
            "precision": [0.70],
            "recall": [0.60],
            "f1": [0.65],
            "roc_auc": [0.8900],
            "pr_auc": [0.7700],
            "cv_f1": [0.64],
            "fit_seconds": [0.1],
        },
        index=["model_a_baseline"],
    ).to_csv(out_dir / "classification_baseline_metrics.csv")

    pd.DataFrame(
        {
            "accuracy": [0.81],
            "precision": [0.71],
            "recall": [0.61],
            "f1": [0.66],
            "roc_auc": [0.8900],
            "pr_auc": [0.7850],
            "cv_f1": [0.65],
            "fit_seconds": [0.2],
        },
        index=["model_b_tuned"],
    ).to_csv(out_dir / "classification_tuned_metrics.csv")

    test_df = evaluate_final_classification(config=cfg)
    assert test_df.index[0] == "model_b_tuned_final_test"
