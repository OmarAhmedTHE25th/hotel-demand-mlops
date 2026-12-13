"""Baseline and tuned ADR workflows using shared preprocessing and saved splits."""

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.data.cleaning import regression_filter
from src.data.loader import load_config
from src.evaluation.regression_eval import (
    compute_regression_metrics,
    plot_baseline_tuned_rmse,
    plot_regression_feature_importance,
    plot_validation_predictions,
)
from src.features.feature_sets import get_features
from src.preprocessing.pipeline import build_preprocessor
from src.regression.models import REGRESSION_MODELS, build_regression_model
from src.tuning.optuna_search import tune_regression_models


def load_training_validation(
    data: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Read the team's manifest without regenerating splits or selecting test data.

    Positions refer to the cleaned, ADR-filtered frame, not the raw CSV.
    Validate the whole partition structurally, but select only train/validation.
    """
    population = regression_filter(data, float(config.get("adr_max", 500)))
    path = Path(config.get("splits_dir", "data/splits")) / "regression_indices.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("index_type") != "zero-based row positions in the input dataframe":
        raise ValueError("Unrecognized shared split index convention.")
    groups = [manifest[name] for name in ("train", "val", "test")]
    if any(not group for group in groups):
        raise ValueError("Every shared split must be nonempty.")
    positions = [position for group in groups for position in group]
    if any(type(position) is not int for position in positions):
        raise ValueError("Shared split positions must be integers.")
    if sorted(positions) != list(range(len(population))):
        raise ValueError("Shared splits must partition the filtered data exactly; check data/version.")
    features = get_features("regression", config)
    if "ADR" in features:
        raise ValueError("ADR must never be an input feature.")
    train = population.iloc[manifest["train"]]
    validation = population.iloc[manifest["val"]]
    return (
        train.loc[:, features], validation.loc[:, features],
        train["ADR"], validation["ADR"],
    )


def fit_baselines(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    config: dict[str, Any],
) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Fit a fresh complete pipeline for each model; evaluate validation only."""
    models = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
    }
    fitted, rows = {}, []
    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor("regression", config, scale=True)),
            ("model", model),
        ])
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        predictions = pipeline.predict(X_val)
        mse = float(mean_squared_error(y_val, predictions))
        rows.append({
            "model": name, "split": "validation",
            "mae": float(mean_absolute_error(y_val, predictions)),
            "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(r2_score(y_val, predictions)),
            "fit_seconds": fit_seconds,
        })
        fitted[name] = pipeline
    return fitted, pd.DataFrame(rows)


_RESULT_COLUMNS = [
    "model",
    "config",
    "preprocessing_config",
    "hyperparameters",
    "train_mae",
    "train_mse",
    "train_rmse",
    "train_r2",
    "cv_rmse_mean",
    "cv_rmse_std",
    "cv_mae_mean",
    "cv_r2_mean",
    "val_mae",
    "val_mse",
    "val_rmse",
    "val_r2",
    "train_time_sec",
    "selection_criterion",
]


def _preprocessing_description(config: dict[str, Any]) -> str:
    """Serialize only settings that affect the regression preprocessor."""
    settings = {
        "regression_exclude_features": config.get(
            "regression_exclude_features", []
        ),
        "log_transform_leadtime": bool(config.get("log_transform_leadtime", True)),
        "scale_numeric": True,
    }
    return json.dumps(settings, sort_keys=True)


def _parameter_description(pipeline: Pipeline) -> str:
    """Serialize the fitted pipeline's estimator parameters."""
    model_name = type(pipeline.named_steps["model"]).__name__
    parameter_names = {
        "Ridge": ("alpha",),
        "RandomForestRegressor": (
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "max_features",
            "random_state",
            "n_jobs",
        ),
        "XGBRegressor": (
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "random_state",
            "n_jobs",
            "tree_method",
        ),
        "LinearRegression": ("fit_intercept", "positive", "tol", "n_jobs"),
    }
    estimator = pipeline.named_steps["model"]
    params = estimator.get_params(deep=False)
    if model_name not in parameter_names:
        raise ValueError(f"Cannot serialize parameters for {model_name}")
    return json.dumps(
        {name: params.get(name) for name in parameter_names[model_name]},
        sort_keys=True,
        allow_nan=False,
    )


def _result_row(
    model_name: str,
    config_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    train_time: float,
    config: dict[str, Any],
    cv_metrics: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """Compute train/validation metrics and assemble a results record."""
    train_metrics = compute_regression_metrics(y_train, pipeline.predict(X_train))
    val_metrics = compute_regression_metrics(y_val, pipeline.predict(X_val))
    return {
        "model": model_name,
        "config": config_name,
        "preprocessing_config": _preprocessing_description(config),
        "hyperparameters": _parameter_description(pipeline),
        **{f"train_{key}": value for key, value in train_metrics.items()},
        "cv_rmse_mean": (cv_metrics or {}).get("cv_rmse_mean"),
        "cv_rmse_std": (cv_metrics or {}).get("cv_rmse_std"),
        "cv_mae_mean": (cv_metrics or {}).get("cv_mae_mean"),
        "cv_r2_mean": (cv_metrics or {}).get("cv_r2_mean"),
        **{f"val_{key}": value for key, value in val_metrics.items()},
        "train_time_sec": train_time,
        "selection_criterion": (
            "lowest validation RMSE among ridge, random_forest, and xgboost "
            "baseline/tuned pipelines"
        ),
    }


def _merge_results(
    rows: list[dict[str, Any]], outputs_dir: Path
) -> pd.DataFrame:
    """Replace matching model/config rows while retaining other completed runs."""
    results_path = outputs_dir / "regression_results.csv"
    updated = pd.DataFrame(rows, columns=_RESULT_COLUMNS)
    if results_path.is_file():
        existing = pd.read_csv(results_path)
        if {"model", "config"}.issubset(existing.columns):
            keys = set(zip(updated["model"], updated["config"]))
            existing = existing.loc[
                [
                    (model, configuration) not in keys
                    for model, configuration in zip(
                        existing["model"], existing["config"]
                    )
                ]
            ]
            updated = pd.concat([existing, updated], ignore_index=True)
    updated = updated.reindex(columns=_RESULT_COLUMNS)
    updated.to_csv(results_path, index=False)
    return updated


def _select_deployed_pipeline(
    results: pd.DataFrame, artifacts_dir: Path
) -> Optional[Path]:
    """Select the saved pipeline with the lowest validation RMSE."""
    candidates = results.loc[
        results["model"].isin(REGRESSION_MODELS)
        & results["config"].isin(["baseline", "tuned"])
        & results["val_rmse"].notna()
    ]
    if candidates.empty:
        return None
    best = candidates.loc[candidates["val_rmse"].idxmin()]
    source = artifacts_dir / (
        f"regression_{best['model']}_{best['config']}.joblib"
    )
    if not source.is_file():
        raise FileNotFoundError(f"Selected model artifact is missing: {source}")
    destination = artifacts_dir / "regression_best.joblib"
    joblib.dump(joblib.load(source), destination)
    return destination


def _load_training_rows(config: dict[str, Any]) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """Load cleaned bookings and select only saved train and validation rows."""
    cleaned_path = Path(config["cleaned_data_path"])
    data = pd.read_csv(cleaned_path)
    return load_training_validation(data, config)


def train_regression(
    model: str = "all", config: Optional[dict[str, Any]] = None
) -> pd.DataFrame:
    """Fit selected baseline pipelines on train and evaluate only on validation."""
    if config is None:
        config = load_config()
    model_names = list(REGRESSION_MODELS) if model == "all" else [model]
    if any(name not in REGRESSION_MODELS for name in model_names):
        raise ValueError(f"Unknown regression model selection: {model}")

    X_train, X_val, y_train, y_val = _load_training_rows(config)
    outputs_dir = Path(config.get("outputs_dir", "outputs"))
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for model_name in model_names:
        pipeline = build_regression_model(model_name, config)
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        joblib.dump(
            pipeline, artifacts_dir / f"regression_{model_name}_baseline.joblib"
        )
        rows.append(
            _result_row(
                model_name,
                "baseline",
                pipeline,
                X_train,
                y_train,
                X_val,
                y_val,
                fit_seconds,
                config,
            )
        )
        name = f"{model_name}_baseline"
        val_pred = pipeline.predict(X_val)
        plot_validation_predictions(y_val, val_pred, name, outputs_dir)
        plot_regression_feature_importance(
            pipeline, model_name, "baseline", outputs_dir
        )

    reference = build_regression_model("linear_regression", config)
    started = perf_counter()
    reference.fit(X_train, y_train)
    reference_seconds = perf_counter() - started
    joblib.dump(
        reference, artifacts_dir / "regression_linear_regression_reference.joblib"
    )
    rows.append(
        _result_row(
            "linear_regression",
            "reference",
            reference,
            X_train,
            y_train,
            X_val,
            y_val,
            reference_seconds,
            config,
        )
    )
    reference_name = "linear_regression_reference"
    plot_validation_predictions(
        y_val, reference.predict(X_val), reference_name, outputs_dir
    )

    results = _merge_results(rows, outputs_dir)
    plot_baseline_tuned_rmse(results, outputs_dir)
    selected = _select_deployed_pipeline(results, artifacts_dir)
    report_columns = [
        "model",
        "config",
        "train_rmse",
        "cv_rmse_mean",
        "val_mae",
        "val_rmse",
        "val_r2",
    ]
    print(
        results.loc[
            results["model"].isin(model_names + ["linear_regression"]),
            report_columns,
        ].to_string(index=False)
    )
    if selected is not None:
        print(f"Selected validation-RMSE model saved to: {selected}")
    print("Regression training used train/validation only; test rows were not selected.")
    return results


def tune_regression(
    model: str = "all",
    config: Optional[dict[str, Any]] = None,
    n_trials: Optional[int] = None,
) -> pd.DataFrame:
    """Tune selected models on train-only CV, then evaluate them on validation."""
    if config is None:
        config = load_config()
    model_names = list(REGRESSION_MODELS) if model == "all" else [model]
    if any(name not in REGRESSION_MODELS for name in model_names):
        raise ValueError(f"Unknown regression model selection: {model}")

    X_train, X_val, y_train, y_val = _load_training_rows(config)
    studies = tune_regression_models(
        model_names, X_train, y_train, config, n_trials=n_trials
    )
    outputs_dir = Path(config.get("outputs_dir", "outputs"))
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for model_name, study in studies.items():
        pipeline = build_regression_model(
            model_name, config, study.best_params
        )
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = perf_counter() - started
        joblib.dump(
            pipeline, artifacts_dir / f"regression_{model_name}_tuned.joblib"
        )
        cv_metrics = {
            key: float(study.best_trial.user_attrs[key])
            for key in (
                "cv_rmse_mean",
                "cv_rmse_std",
                "cv_mae_mean",
                "cv_r2_mean",
            )
        }
        rows.append(
            _result_row(
                model_name,
                "tuned",
                pipeline,
                X_train,
                y_train,
                X_val,
                y_val,
                fit_seconds,
                config,
                cv_metrics,
            )
        )
        name = f"{model_name}_tuned"
        plot_validation_predictions(
            y_val, pipeline.predict(X_val), name, outputs_dir
        )
        plot_regression_feature_importance(
            pipeline, model_name, "tuned", outputs_dir
        )

    results = _merge_results(rows, outputs_dir)
    plot_baseline_tuned_rmse(results, outputs_dir)
    selected = _select_deployed_pipeline(results, artifacts_dir)
    report_columns = [
        "model",
        "config",
        "train_rmse",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_mae",
        "val_rmse",
        "val_r2",
    ]
    print(
        results.loc[results["model"].isin(model_names), report_columns].to_string(
            index=False
        )
    )
    if selected is not None:
        print(f"Selected validation-RMSE model saved to: {selected}")
    print("Optuna CV used train rows only; validation was not part of tuning.")
    return results
