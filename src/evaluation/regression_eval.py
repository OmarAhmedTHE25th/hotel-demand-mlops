"""Metrics and visual evaluation helpers for ADR regression."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
) -> dict[str, float]:
    """Return MAE, MSE, RMSE, and R2 for a regression prediction."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_validation_predictions(
    y_true: pd.Series, y_pred: np.ndarray, name: str, output_dir: Path
) -> None:
    """Save predicted-vs-actual and residual-vs-predicted validation plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predicted, alpha=0.35, s=12)
    bounds = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    axis.plot(bounds, bounds, color="red", linestyle="--")
    axis.set(
        xlabel="Actual ADR",
        ylabel="Predicted ADR",
        title=f"Validation: Predicted vs Actual ({name})",
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"regression_{name}_predicted_vs_actual.png")
    plt.close(fig)

    residuals = actual - predicted
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(predicted, residuals, alpha=0.35, s=12)
    axis.axhline(0, color="red", linestyle="--")
    axis.set(
        xlabel="Predicted ADR",
        ylabel="Residual (actual - predicted)",
        title=f"Validation Residuals ({name})",
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"regression_{name}_residuals_vs_predicted.png")
    plt.close(fig)


def plot_regression_feature_importance(
    pipeline: Any, model_name: str, config_name: str, output_dir: Path
) -> None:
    """Save the top 15 tree feature importances with transformed feature names."""
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = np.asarray(estimator.feature_importances_)
    if len(feature_names) != len(importances):
        raise ValueError("Transformed feature names do not match model importances.")
    top = np.argsort(importances)[-15:][::-1]

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 6))
    axis.barh(feature_names[top][::-1], importances[top][::-1])
    axis.set(
        xlabel="Feature importance",
        title=f"Top 15 Feature Importances ({model_name}, {config_name})",
    )
    fig.tight_layout()
    fig.savefig(
        output_dir
        / f"regression_{model_name}_{config_name}_feature_importance.png"
    )
    plt.close(fig)


def plot_baseline_tuned_rmse(results: pd.DataFrame, output_dir: Path) -> None:
    """Save the three required models' validation baseline/tuned RMSE comparison."""
    required = {"ridge", "random_forest", "xgboost"}
    comparison = results.loc[
        results["model"].isin(required) & results["config"].isin(["baseline", "tuned"])
    ]
    if not required.issubset(set(comparison["model"])) or not {
        "baseline",
        "tuned",
    }.issubset(set(comparison["config"])):
        return

    pivot = comparison.pivot(index="model", columns="config", values="val_rmse")
    pivot = pivot.reindex(["ridge", "random_forest", "xgboost"])
    output_dir.mkdir(parents=True, exist_ok=True)
    axis = pivot.plot(kind="bar", figsize=(8, 5))
    axis.set(ylabel="Validation RMSE", title="Baseline vs Tuned ADR Models")
    axis.set_xlabel("Model")
    axis.figure.tight_layout()
    axis.figure.savefig(output_dir / "regression_baseline_vs_tuned_rmse.png")
    plt.close(axis.figure)


def evaluate_regression_test(
    model_names: list[str], config: dict[str, Any]
) -> pd.DataFrame:
    """Score saved candidates on the test partition once, after model selection."""
    import joblib

    from src.data.loader import load_config
    from src.preprocessing.splits import split_regression

    if not config:
        config = load_config()
    outputs_dir = Path(config.get("outputs_dir", "outputs"))
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    results_path = outputs_dir / "regression_results.csv"
    if not results_path.is_file():
        raise FileNotFoundError("Run regression train and tune before evaluation.")

    results = pd.read_csv(results_path)
    candidates = results.loc[
        results["model"].isin(model_names)
        & results["config"].isin(["baseline", "tuned", "reference"])
    ]
    for model_name in model_names:
        available = set(candidates.loc[candidates["model"] == model_name, "config"])
        if not {"baseline", "tuned"}.issubset(available):
            raise FileNotFoundError(
                f"Both baseline and tuned results are required for {model_name}."
            )

    data = pd.read_csv(config["cleaned_data_path"])
    _, _, X_test, _, _, y_test = split_regression(data, config)
    rows = []
    for row in candidates.itertuples(index=False):
        suffix = "reference" if row.config == "reference" else row.config
        artifact_path = artifacts_dir / f"regression_{row.model}_{suffix}.joblib"
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing fitted pipeline: {artifact_path}")
        pipeline = joblib.load(artifact_path)
        metrics = compute_regression_metrics(y_test, pipeline.predict(X_test))
        rows.append({"model": row.model, "config": row.config, **metrics})

    test_results = pd.DataFrame(rows)
    test_path = outputs_dir / "regression_test_results.csv"
    test_results.to_csv(test_path, index=False)
    comparison = test_results.loc[
        test_results["config"].isin(["baseline", "tuned"])
    ].sort_values(["model", "config"])
    print("\n=== Final Regression Test Comparison ===")
    print(comparison[["model", "config", "mae", "rmse", "r2"]].to_string(index=False))
    print(f"Test metrics saved to: {test_path}")
    return test_results
