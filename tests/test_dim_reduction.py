"""Unit tests for PCA and LDA dimensionality reduction experiments."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.dim_reduction import (
    compute_pca_variance_table,
    run_dim_reduction_experiments,
    select_n_components_for_variance,
)


def _make_synthetic_cleaned_h2(n_rows: int = 120) -> pd.DataFrame:
    """Create a small synthetic H2_clean-compatible DataFrame for fast tests."""
    rng = np.random.default_rng(42)
    months = ["January", "April", "July", "October"]
    segments = ["Online TA", "Direct", "Corporate", "Groups"]
    channels = ["TA/TO", "Direct", "Corporate"]
    deposits = ["No Deposit", "Non Refund"]
    customers = ["Transient", "Transient-Party", "Contract"]
    meals = ["BB", "HB", "SC"]
    rooms = ["A", "B", "D"]
    countries = ["PRT", "GBR", "FRA", "ESP"]

    lead_time = rng.integers(0, 300, size=n_rows)
    stays_wknd = rng.integers(0, 3, size=n_rows)
    stays_wk = rng.integers(1, 5, size=n_rows)
    adults = rng.integers(1, 4, size=n_rows)
    is_canceled = ((lead_time > 120).astype(int) ^ (rng.random(n_rows) < 0.2)).astype(int)
    adr = np.clip(60 + 18 * adults + 0.1 * lead_time + rng.normal(0, 15, size=n_rows), 20, 400)

    return pd.DataFrame(
        {
            "IsCanceled": is_canceled,
            "LeadTime": lead_time,
            "ArrivalDateYear": rng.choice([2015, 2016, 2017], size=n_rows),
            "ArrivalDateMonth": rng.choice(months, size=n_rows),
            "ArrivalDateWeekNumber": rng.integers(1, 53, size=n_rows),
            "ArrivalDateDayOfMonth": rng.integers(1, 29, size=n_rows),
            "StaysInWeekendNights": stays_wknd,
            "StaysInWeekNights": stays_wk,
            "Adults": adults,
            "Children": rng.choice([0.0, 1.0], size=n_rows, p=[0.85, 0.15]),
            "Babies": np.zeros(n_rows, dtype=int),
            "Meal": rng.choice(meals, size=n_rows),
            "Country": rng.choice(countries, size=n_rows),
            "MarketSegment": rng.choice(segments, size=n_rows),
            "DistributionChannel": rng.choice(channels, size=n_rows),
            "IsRepeatedGuest": rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]),
            "PreviousCancellations": rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]),
            "PreviousBookingsNotCanceled": rng.integers(0, 3, size=n_rows),
            "ReservedRoomType": rng.choice(rooms, size=n_rows),
            "AssignedRoomType": rng.choice(rooms, size=n_rows),
            "BookingChanges": np.zeros(n_rows, dtype=int),
            "DepositType": rng.choice(deposits, size=n_rows),
            "Agent": rng.choice(["9", "14", None], size=n_rows),
            "Company": rng.choice(["40", None], size=n_rows, p=[0.1, 0.9]),
            "DaysInWaitingList": np.zeros(n_rows, dtype=int),
            "CustomerType": rng.choice(customers, size=n_rows),
            "ADR": adr,
            "RequiredCarParkingSpaces": rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]),
            "TotalOfSpecialRequests": rng.integers(0, 4, size=n_rows),
            "ReservationStatus": np.where(is_canceled == 1, "Canceled", "Check-Out"),
            "ReservationStatusDate": "2017-07-01",
        }
    )


def test_pca_variance_selection() -> None:
    """Cumulative explained variance selects the minimal component count."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 10))
    table, _ = compute_pca_variance_table(X, random_seed=42)
    assert len(table) == 10
    assert np.isclose(table["cumulative_explained_variance"].iloc[-1], 1.0)
    k = select_n_components_for_variance(table, threshold=0.90)
    assert 1 <= k <= 10
    assert table.loc[table["component"] == k, "cumulative_explained_variance"].iloc[0] >= 0.90


def test_dim_reduction_end_to_end(tmp_path: Path) -> None:
    """PCA and LDA experiments run without leakage and save outputs and artifacts."""
    df = _make_synthetic_cleaned_h2(n_rows=140)
    cleaned_path = tmp_path / "H2_clean.csv"
    df.to_csv(cleaned_path, index=False)

    cfg = {
        "cleaned_data_path": str(cleaned_path),
        "outputs_dir": str(tmp_path / "outputs"),
        "artifacts_dir": str(tmp_path / "artifacts"),
        "splits_dir": str(tmp_path / "splits"),
        "adr_max": 500,
        "classification_use_adr": False,
        "log_transform_leadtime": True,
        "random_seed": 42,
        "test_size": 0.15,
        "val_size": 0.15,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests",
        ],
    }

    summary = run_dim_reduction_experiments(task="all", config=cfg, save_artifacts=True)
    assert summary["fitted_on_train_only"] is True
    assert summary["final_test_set_scored"] is False
    assert summary["classification"]["lda_n_components"] == 1

    out_dir = tmp_path / "outputs" / "dim_reduction"
    cls_df = pd.read_csv(out_dir / "classification_dim_reduction_comparison.csv")
    reg_df = pd.read_csv(out_dir / "regression_dim_reduction_comparison.csv")
    assert set(cls_df["feature_space"]) == {"original", "pca", "lda"}
    assert set(cls_df["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert set(reg_df["feature_space"]) == {"original", "pca"}
    assert set(reg_df["model"]) == {"ridge", "xgboost"}

    for plot_name in (
        "pca_explained_variance_classification.png",
        "pca_explained_variance_regression.png",
        "classification_dim_reduction_comparison.png",
        "regression_dim_reduction_comparison.png",
    ):
        assert (out_dir / plot_name).is_file()

    # Verify saved PCA/LDA artifacts load and transform cleanly
    art_dir = tmp_path / "artifacts"
    pca_cls = joblib.load(art_dir / "pca_classification.joblib")
    lda_cls = joblib.load(art_dir / "lda_classification.joblib")
    pca_reg = joblib.load(art_dir / "pca_regression.joblib")
    assert pca_cls.transform(df.iloc[:5]).shape[0] == 5
    assert lda_cls.transform(df.iloc[:5]).shape == (5, 1)
    assert pca_reg.transform(df.iloc[:5]).shape[0] == 5
