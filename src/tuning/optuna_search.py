"""Train-only Optuna search for ADR regression pipelines."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, cross_validate

from src.regression.models import REGRESSION_MODELS, build_regression_model
from src.tuning.search_spaces import suggest_regression_params


def regression_objective(
    trial: Any,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
) -> float:
    """Return mean 5-fold train-only RMSE and record companion CV metrics."""
    params = suggest_regression_params(trial, model_name)
    estimator = build_regression_model(model_name, config, params)
    folds = KFold(
        n_splits=5, shuffle=True, random_state=int(config.get("random_seed", 42))
    )
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=folds,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=1,
        error_score="raise",
    )
    rmse = -scores["test_rmse"]
    trial.set_user_attr("cv_rmse_mean", float(np.mean(rmse)))
    trial.set_user_attr("cv_rmse_std", float(np.std(rmse)))
    trial.set_user_attr("cv_mae_mean", float(-np.mean(scores["test_mae"])))
    trial.set_user_attr("cv_r2_mean", float(np.mean(scores["test_r2"])))
    return float(np.mean(rmse))


def tune_regression_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    n_trials: int | None = None,
) -> optuna.Study:
    """Optimize one model using only the supplied training partition."""
    if model_name not in REGRESSION_MODELS:
        raise ValueError(f"Unknown regression model: {model_name}")
    seed = int(config.get("random_seed", 42))
    trial_count = int(
        n_trials if n_trials is not None else config.get("n_trials", 30)
    )
    if trial_count < 1:
        raise ValueError("n_trials must be at least 1")
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(
        lambda trial: regression_objective(
            trial, model_name, X_train, y_train, config
        ),
        n_trials=trial_count,
    )
    return study


def tune_regression_models(
    model_names: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict[str, Any],
    n_trials: int | None = None,
) -> dict[str, optuna.Study]:
    """Tune multiple models and persist parameters and every trial result."""
    studies = {
        name: tune_regression_model(name, X_train, y_train, config, n_trials)
        for name in model_names
    }
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir = Path(config.get("outputs_dir", "outputs"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_params = {
        name: {
            "best_params": study.best_params,
            "cv_rmse_mean": study.best_trial.user_attrs["cv_rmse_mean"],
            "cv_rmse_std": study.best_trial.user_attrs["cv_rmse_std"],
            "cv_mae_mean": study.best_trial.user_attrs["cv_mae_mean"],
            "cv_r2_mean": study.best_trial.user_attrs["cv_r2_mean"],
            "n_trials": len(study.trials),
        }
        for name, study in studies.items()
    }
    params_path = artifacts_dir / "regression_best_params.json"
    existing_params: dict[str, Any] = {}
    if params_path.is_file():
        existing_params = json.loads(params_path.read_text(encoding="utf-8"))
    existing_params.update(best_params)
    params_path.write_text(
        json.dumps(existing_params, indent=2) + "\n",
        encoding="utf-8",
    )

    trial_rows = []
    for model_name, study in studies.items():
        for trial in study.trials:
            trial_rows.append(
                {
                    "model": model_name,
                    "trial": trial.number,
                    "state": trial.state.name,
                    "objective_rmse": trial.value,
                    "cv_rmse_mean": trial.user_attrs.get("cv_rmse_mean"),
                    "cv_rmse_std": trial.user_attrs.get("cv_rmse_std"),
                    "cv_mae_mean": trial.user_attrs.get("cv_mae_mean"),
                    "cv_r2_mean": trial.user_attrs.get("cv_r2_mean"),
                    "hyperparameters": json.dumps(trial.params, sort_keys=True),
                }
            )
    history = pd.DataFrame(trial_rows)
    history_path = outputs_dir / "regression_optuna_trials.csv"
    if history_path.is_file():
        previous = pd.read_csv(history_path)
        previous = previous.loc[~previous["model"].isin(model_names)]
        history = pd.concat([previous, history], ignore_index=True)
    history.to_csv(history_path, index=False)
    return studies
