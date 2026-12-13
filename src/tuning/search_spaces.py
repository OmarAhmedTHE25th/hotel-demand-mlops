"""Optuna search spaces for ADR regression.

Ridge searches alpha in [1e-3, 1e3] on a logarithmic scale. Random forest
searches n_estimators [100, 500], max_depth [5, 40], min_samples_leaf [1, 10],
and max_features [0.3, 1.0]. XGBoost searches n_estimators [100, 600],
max_depth [3, 10], log-scale learning_rate [0.01, 0.3], subsample and
colsample_bytree [0.6, 1.0], and min_child_weight [1, 10].
"""

from typing import Any


def suggest_regression_params(trial: Any, model_name: str) -> dict[str, Any]:
    """Suggest one model's hyperparameters from its documented search space."""
    if model_name == "ridge":
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 40),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        }
    raise ValueError(f"Unknown regression model: {model_name}")
