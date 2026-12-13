"""Check holdout isolation and shared-split reuse for ADR baselines."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.regression.train import fit_baselines, load_training_validation
from src.regression.models import REGRESSION_MODELS, get_regression_models
from src.evaluation.regression_eval import compute_regression_metrics
from src.features.feature_sets import get_features
from src.tuning.optuna_search import regression_objective
from tests.test_splits import make_synthetic_data


def setup_data(tmp_path):
    data = make_synthetic_data(40)
    manifest = {
        "index_type": "zero-based row positions in the input dataframe",
        "train": list(range(28)), "val": list(range(28, 34)),
        "test": list(range(34, 40)),
    }
    path = tmp_path / "regression_indices.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "splits_dir": str(tmp_path), "adr_max": 500,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces", "TotalOfSpecialRequests"
        ],
    }
    return data, config, path


def test_uses_saved_positions_and_leaves_manifest_unchanged(tmp_path):
    data, config, path = setup_data(tmp_path)
    original = path.read_bytes()
    X_train, X_val, y_train, y_val = load_training_validation(data, config)
    assert X_train.index.tolist() == list(range(28))
    assert X_val.index.tolist() == list(range(28, 34))
    assert path.read_bytes() == original
    assert not {"ADR", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"} & set(X_train)
    assert y_train.name == y_val.name == "ADR"


def test_rejects_overlapping_or_stale_manifest(tmp_path):
    data, config, path = setup_data(tmp_path)
    manifest = json.loads(path.read_text())
    manifest["test"][0] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="partition"):
        load_training_validation(data, config)


def test_validation_does_not_fit_imputer_or_encoder(tmp_path):
    data, config, _ = setup_data(tmp_path)
    data.loc[:27, "Children"] = np.nan
    data.loc[0, "Children"] = 2.0
    data.loc[28:33, "Children"] = 1000.0
    data.loc[28:33, "Meal"] = "validation_only"
    X_train, X_val, y_train, y_val = load_training_validation(data, config)
    fitted, metrics = fit_baselines(X_train, X_val, y_train, y_val, config)
    pipeline = fitted["linear_regression"]
    columns = pipeline.named_steps["preprocessor"].named_steps["columns"]
    numeric = columns.named_transformers_["numeric"]
    names = next(names for name, _, names in columns.transformers_ if name == "numeric")
    assert numeric.named_steps["imputer"].statistics_[names.index("Children")] == 2.0
    encoder = columns.named_transformers_["low_cardinality"].named_steps["encoder"]
    assert all("validation_only" not in categories for categories in encoder.categories_)
    assert metrics["split"].eq("validation").all()
    assert np.isfinite(metrics[["mae", "mse", "rmse", "r2"]].to_numpy()).all()
    np.testing.assert_allclose(
        fitted["dummy_mean"].predict(X_val), y_train.mean()
    )
    artifact_path = tmp_path / "linear.joblib"
    joblib.dump(pipeline, artifact_path)
    np.testing.assert_allclose(
        joblib.load(artifact_path).predict(X_val), pipeline.predict(X_val)
    )


def test_test_values_cannot_change_training_or_validation(tmp_path):
    data, config, _ = setup_data(tmp_path)
    first = load_training_validation(data, config)
    data.loc[34:, "ADR"] = 499.0
    data.loc[34:, "Meal"] = "test_only"
    second = load_training_validation(data, config)
    for before, after in zip(first, second):
        if isinstance(before, pd.DataFrame):
            pd.testing.assert_frame_equal(before, after)
        else:
            pd.testing.assert_series_equal(before, after)


def test_all_regression_model_pipelines_fit_and_predict():
    data = make_synthetic_data(40)
    config = {
        "random_seed": 42,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests",
        ],
    }
    X = data.loc[:, get_features("regression", config)]
    y = data["ADR"]

    assert tuple(get_regression_models(config)) == REGRESSION_MODELS
    for pipeline in get_regression_models(config).values():
        pipeline.fit(X, y)
        predictions = pipeline.predict(X.iloc[:4])
        assert predictions.shape == (4,)
        assert np.isfinite(predictions).all()


def test_regression_metrics_known_values():
    metrics = compute_regression_metrics(
        np.array([3.0, 5.0]), np.array([2.0, 7.0])
    )
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["mse"] == pytest.approx(2.5)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2.5))
    assert metrics["r2"] == pytest.approx(-1.5)


def test_optuna_objective_scores_only_supplied_training_rows(monkeypatch):
    import src.tuning.optuna_search as search

    data = make_synthetic_data(20)
    config = {
        "random_seed": 42,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests",
        ],
    }
    X_train = data.loc[:13, get_features("regression", config)]
    y_train = data.loc[:13, "ADR"]
    calls = {}

    def fake_cross_validate(estimator, X, y, **kwargs):
        calls["X"] = X
        calls["y"] = y
        calls["kwargs"] = kwargs
        return {
            "test_rmse": np.array([-10.0, -11.0, -12.0, -13.0, -14.0]),
            "test_mae": np.array([-5.0, -6.0, -7.0, -8.0, -9.0]),
            "test_r2": np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        }

    class Trial:
        user_attrs = {}

        def suggest_float(self, name, low, high, log=False):
            return 1.0

        def set_user_attr(self, name, value):
            self.user_attrs[name] = value

    monkeypatch.setattr(search, "cross_validate", fake_cross_validate)
    trial = Trial()
    score = regression_objective(trial, "ridge", X_train, y_train, config)

    assert calls["X"] is X_train
    assert calls["y"] is y_train
    assert calls["kwargs"]["cv"].n_splits == 5
    assert score == pytest.approx(12.0)
    assert trial.user_attrs["cv_mae_mean"] == pytest.approx(7.0)


def test_regression_pipeline_predictions_survive_joblib_round_trip(tmp_path):
    data = make_synthetic_data(40)
    config = {
        "random_seed": 42,
        "regression_exclude_features": [
            "RequiredCarParkingSpaces",
            "TotalOfSpecialRequests",
        ],
    }
    X = data.loc[:, get_features("regression", config)]
    y = data["ADR"]
    pipeline = get_regression_models(config)["ridge"].fit(X, y)
    before = pipeline.predict(X.iloc[:5])
    artifact = tmp_path / "regression_pipeline.joblib"
    joblib.dump(pipeline, artifact)

    after = joblib.load(artifact).predict(X.iloc[:5])
    np.testing.assert_array_equal(before, after)
