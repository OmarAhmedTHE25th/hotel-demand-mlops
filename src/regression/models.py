"""Full preprocessing-and-estimator pipelines for ADR regression."""

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preprocessing.pipeline import build_preprocessor


REGRESSION_MODELS = ("ridge", "random_forest", "xgboost")


def build_regression_model(
    model_name: str, config: dict[str, Any], params: dict[str, Any] | None = None
) -> Pipeline:
    """Create a raw-booking pipeline with default or supplied estimator parameters."""
    if model_name not in REGRESSION_MODELS and model_name != "linear_regression":
        raise ValueError(f"Unknown regression model: {model_name}")

    seed = int(config.get("random_seed", 42))
    model_params = dict(params or {})
    if model_name == "ridge":
        model_params.setdefault("alpha", 1.0)
        estimator = Ridge(**model_params)
    elif model_name == "random_forest":
        estimator = RandomForestRegressor(
            random_state=seed, n_jobs=-1, **model_params
        )
    elif model_name == "xgboost":
        estimator = XGBRegressor(
            random_state=seed, n_jobs=-1, tree_method="hist", **model_params
        )
    else:
        estimator = LinearRegression(**model_params)

    return Pipeline(
        [
            ("preprocessor", build_preprocessor("regression", config)),
            ("model", estimator),
        ]
    )


def get_regression_models(config: dict[str, Any]) -> dict[str, Pipeline]:
    """Return fresh baseline pipelines for the required regression models."""
    return {
        model_name: build_regression_model(model_name, config)
        for model_name in REGRESSION_MODELS
    }
