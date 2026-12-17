"""PCA and LDA dimensionality reduction experiments for supervised tasks.

All transformations (preprocessing, PCA, LDA) are fitted strictly inside
training pipelines on X_train (and y_train for LDA) and evaluated on the
held-out validation split so there is zero train/val/test leakage.
"""

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification.evaluate import compute_classification_metrics
from src.classification.models import get_baseline_models as get_classification_models
from src.data.loader import load_config
from src.evaluation.regression_eval import compute_regression_metrics
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.splits import split_classification, split_regression
from src.regression.models import build_regression_model


DEFAULT_PCA_VARIANCE = 0.95


def compute_pca_variance_table(
    X_train_transformed: np.ndarray,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, PCA]:
    """Fit full PCA on training features and return per-component variance table."""
    full_pca = PCA(random_state=random_seed)
    full_pca.fit(X_train_transformed)
    ratios = full_pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    table = pd.DataFrame(
        {
            "component": np.arange(1, len(ratios) + 1),
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance": cumulative,
        }
    )
    return table, full_pca


def select_n_components_for_variance(
    variance_table: pd.DataFrame, threshold: float = DEFAULT_PCA_VARIANCE
) -> int:
    """Return the smallest component count reaching the target cumulative variance."""
    matching = variance_table.loc[
        variance_table["cumulative_explained_variance"] >= threshold, "component"
    ]
    if matching.empty:
        return int(len(variance_table))
    return int(matching.iloc[0])


def plot_pca_explained_variance(
    variance_table: pd.DataFrame,
    n_selected: int,
    threshold: float,
    task_label: str,
    output_path: Path,
) -> None:
    """Save scree and cumulative explained variance plot with threshold marker."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    top_k = min(30, len(variance_table))
    subset = variance_table.iloc[:top_k]
    axes[0].bar(subset["component"], subset["explained_variance_ratio"], alpha=0.8)
    axes[0].set(
        title=f"PCA Scree Plot — {task_label} (first {top_k} PCs)",
        xlabel="Principal Component",
        ylabel="Explained Variance Ratio",
    )
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].plot(
        variance_table["component"],
        variance_table["cumulative_explained_variance"],
        marker="o",
        markersize=3,
    )
    axes[1].axhline(threshold, color="red", linestyle="--", label=f"{threshold:.0%} threshold")
    axes[1].axvline(
        n_selected,
        color="green",
        linestyle=":",
        label=f"Selected k = {n_selected}",
    )
    axes[1].set(
        title=f"Cumulative Explained Variance — {task_label}",
        xlabel="Number of Principal Components",
        ylabel="Cumulative Explained Variance",
        ylim=(0.0, 1.05),
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_classification_dim_reduction(
    results: pd.DataFrame, output_path: Path
) -> None:
    """Plot ROC-AUC and F1 across Original, PCA, and LDA feature spaces."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = ["original", "pca", "lda"]
    for ax, (metric, title) in zip(
        axes,
        (("roc_auc", "Validation ROC-AUC"), ("f1", "Validation F1")),
    ):
        pivot = results.pivot(index="model", columns="feature_space", values=metric)
        pivot = pivot.reindex(columns=[c for c in order if c in pivot.columns])
        pivot.plot(kind="bar", ax=ax)
        ax.set(title=title, xlabel="Classifier", ylabel=metric)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Task B Classification: Original vs. PCA vs. LDA Features")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_regression_dim_reduction(results: pd.DataFrame, output_path: Path) -> None:
    """Plot RMSE and R2 across Original and PCA feature spaces."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = ["original", "pca"]
    for ax, (metric, title) in zip(
        axes,
        (("rmse", "Validation RMSE (lower is better)"), ("r2", "Validation R² (higher is better)")),
    ):
        pivot = results.pivot(index="model", columns="feature_space", values=metric)
        pivot = pivot.reindex(columns=[c for c in order if c in pivot.columns])
        pivot.plot(kind="bar", ax=ax)
        ax.set(title=title, xlabel="Regressor", ylabel=metric)
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Task A Regression: Original vs. PCA Features")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def run_classification_dim_reduction(
    config: Optional[Dict[str, Any]] = None,
    variance_threshold: float = DEFAULT_PCA_VARIANCE,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare Original, PCA, and LDA features on Task B classification."""
    if config is None:
        config = load_config()

    seed = int(config.get("random_seed", 42))
    data = pd.read_csv(config["cleaned_data_path"])
    X_train, X_val, _, y_train, y_val, _ = split_classification(data, config)

    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "dim_reduction"
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Fit preprocessor + full PCA strictly on X_train to report explained variance
    base_prep = build_preprocessor("classification", config, scale=True)
    X_train_num = np.asarray(base_prep.fit_transform(X_train), dtype=float)
    n_original = int(X_train_num.shape[1])

    var_table, _ = compute_pca_variance_table(X_train_num, random_seed=seed)
    n_pca = select_n_components_for_variance(var_table, threshold=variance_threshold)
    var_table.to_csv(outputs_dir / "pca_explained_variance_classification.csv", index=False)
    plot_pca_explained_variance(
        var_table,
        n_selected=n_pca,
        threshold=variance_threshold,
        task_label="Classification",
        output_path=outputs_dir / "pca_explained_variance_classification.png",
    )

    # Save standalone fitted PCA & LDA pipelines on training data
    pca_transformer = Pipeline(
        [
            ("preprocessor", build_preprocessor("classification", config, scale=True)),
            ("pca", PCA(n_components=n_pca, random_state=seed)),
        ]
    )
    pca_transformer.fit(X_train)

    lda_transformer = Pipeline(
        [
            ("preprocessor", build_preprocessor("classification", config, scale=True)),
            ("lda", LinearDiscriminantAnalysis()),
        ]
    )
    lda_transformer.fit(X_train, y_train)
    n_lda = int(lda_transformer.transform(X_train[:5]).shape[1])

    if save_artifacts:
        joblib.dump(pca_transformer, artifacts_dir / "pca_classification.joblib")
        joblib.dump(lda_transformer, artifacts_dir / "lda_classification.joblib")

    rows = []
    for model_name in ("logistic_regression", "random_forest", "xgboost"):
        for space in ("original", "pca", "lda"):
            estimator = get_classification_models(random_seed=seed)[model_name]
            steps: list[tuple[str, Any]] = [
                ("preprocessor", build_preprocessor("classification", config, scale=True))
            ]
            if space == "pca":
                steps.append(("pca", PCA(n_components=n_pca, random_state=seed)))
                n_feats = n_pca
            elif space == "lda":
                steps.append(("lda", LinearDiscriminantAnalysis()))
                n_feats = n_lda
            else:
                n_feats = n_original
            steps.append(("model", estimator))

            pipe = Pipeline(steps)
            started = perf_counter()
            pipe.fit(X_train, y_train)
            fit_seconds = perf_counter() - started

            y_pred = pipe.predict(X_val)
            y_prob = pipe.predict_proba(X_val)[:, 1] if hasattr(pipe, "predict_proba") else None
            metrics = compute_classification_metrics(y_val, y_pred, y_prob)
            rows.append(
                {
                    "task": "classification",
                    "model": model_name,
                    "feature_space": space,
                    "n_features": n_feats,
                    **metrics,
                    "fit_seconds": fit_seconds,
                }
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(outputs_dir / "classification_dim_reduction_comparison.csv", index=False)
    plot_classification_dim_reduction(
        results_df, outputs_dir / "classification_dim_reduction_comparison.png"
    )

    summary = {
        "n_original_features": n_original,
        "pca_variance_threshold": variance_threshold,
        "pca_n_components": n_pca,
        "pca_achieved_variance": float(
            var_table.loc[var_table["component"] == n_pca, "cumulative_explained_variance"].iloc[0]
        ),
        "lda_n_components": n_lda,
        "lda_note": "Binary target IsCanceled yields min(n_features, n_classes - 1) = 1 linear discriminant.",
    }
    print("\n=== Classification Dimensionality Reduction (Original vs. PCA vs. LDA) ===")
    print(results_df.to_string(index=False))
    return results_df, summary


def run_regression_dim_reduction(
    config: Optional[Dict[str, Any]] = None,
    variance_threshold: float = DEFAULT_PCA_VARIANCE,
    save_artifacts: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare Original vs. PCA features on Task A regression models."""
    if config is None:
        config = load_config()

    seed = int(config.get("random_seed", 42))
    data = pd.read_csv(config["cleaned_data_path"])
    X_train, X_val, _, y_train, y_val, _ = split_regression(data, config)

    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "dim_reduction"
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    base_prep = build_preprocessor("regression", config, scale=True)
    X_train_num = np.asarray(base_prep.fit_transform(X_train), dtype=float)
    n_original = int(X_train_num.shape[1])

    var_table, _ = compute_pca_variance_table(X_train_num, random_seed=seed)
    n_pca = select_n_components_for_variance(var_table, threshold=variance_threshold)
    var_table.to_csv(outputs_dir / "pca_explained_variance_regression.csv", index=False)
    plot_pca_explained_variance(
        var_table,
        n_selected=n_pca,
        threshold=variance_threshold,
        task_label="Regression",
        output_path=outputs_dir / "pca_explained_variance_regression.png",
    )

    pca_transformer = Pipeline(
        [
            ("preprocessor", build_preprocessor("regression", config, scale=True)),
            ("pca", PCA(n_components=n_pca, random_state=seed)),
        ]
    )
    pca_transformer.fit(X_train)
    if save_artifacts:
        joblib.dump(pca_transformer, artifacts_dir / "pca_regression.joblib")

    rows = []
    for model_name in ("ridge", "xgboost"):
        for space in ("original", "pca"):
            base_pipeline = build_regression_model(model_name, config)
            estimator = base_pipeline.named_steps["model"]
            steps: list[tuple[str, Any]] = [
                ("preprocessor", build_preprocessor("regression", config, scale=True))
            ]
            if space == "pca":
                steps.append(("pca", PCA(n_components=n_pca, random_state=seed)))
                n_feats = n_pca
            else:
                n_feats = n_original
            steps.append(("model", estimator))

            pipe = Pipeline(steps)
            started = perf_counter()
            pipe.fit(X_train, y_train)
            fit_seconds = perf_counter() - started

            y_pred = pipe.predict(X_val)
            metrics = compute_regression_metrics(y_val, y_pred)
            rows.append(
                {
                    "task": "regression",
                    "model": model_name,
                    "feature_space": space,
                    "n_features": n_feats,
                    **metrics,
                    "fit_seconds": fit_seconds,
                }
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(outputs_dir / "regression_dim_reduction_comparison.csv", index=False)
    plot_regression_dim_reduction(
        results_df, outputs_dir / "regression_dim_reduction_comparison.png"
    )

    summary = {
        "n_original_features": n_original,
        "pca_variance_threshold": variance_threshold,
        "pca_n_components": n_pca,
        "pca_achieved_variance": float(
            var_table.loc[var_table["component"] == n_pca, "cumulative_explained_variance"].iloc[0]
        ),
    }
    print("\n=== Regression Dimensionality Reduction (Original vs. PCA) ===")
    print(results_df.to_string(index=False))
    return results_df, summary


def run_dim_reduction_experiments(
    task: str = "all",
    config: Optional[Dict[str, Any]] = None,
    variance_threshold: float = DEFAULT_PCA_VARIANCE,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run PCA/LDA experiments for classification, regression, or both."""
    if config is None:
        config = load_config()
    if task not in {"classification", "regression", "all"}:
        raise ValueError(f"Unsupported task {task!r}; expected classification, regression, or all.")

    summary: Dict[str, Any] = {
        "variance_threshold": variance_threshold,
        "fitted_on_train_only": True,
        "final_test_set_scored": False,
    }
    if task in {"classification", "all"}:
        _, cls_summary = run_classification_dim_reduction(
            config=config,
            variance_threshold=variance_threshold,
            save_artifacts=save_artifacts,
        )
        summary["classification"] = cls_summary
    if task in {"regression", "all"}:
        _, reg_summary = run_regression_dim_reduction(
            config=config,
            variance_threshold=variance_threshold,
            save_artifacts=save_artifacts,
        )
        summary["regression"] = reg_summary

    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "dim_reduction"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "dim_reduction_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nDimensionality reduction outputs written to: {outputs_dir}")
    return summary
