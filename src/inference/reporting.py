"""CLI inspection and summary views for saved model comparisons and artifacts."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from src.data.loader import load_config


def _print_csv_if_exists(path: Path, title: str, columns: Optional[list[str]] = None) -> bool:
    """Print a CSV table if present; return True if displayed."""
    if not path.is_file():
        print(f"  [not yet generated] {path}")
        return False
    df = pd.read_csv(path)
    if columns:
        keep = [c for c in columns if c in df.columns]
        if keep:
            df = df.loc[:, keep]
    print(f"\n--- {title} ({path}) ---")
    print(df.to_string(index=False))
    return True


def _print_json_if_exists(path: Path, title: str) -> bool:
    """Print a JSON file if present; return True if displayed."""
    if not path.is_file():
        print(f"  [not yet generated] {path}")
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n--- {title} ({path}) ---")
    print(json.dumps(payload, indent=2))
    return True


def show_project_summary(
    task: str = "all",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Display saved comparison tables, tuning parameters, test metrics, and artifacts."""
    if config is None:
        config = load_config()
    if task not in {"regression", "classification", "clustering", "dim_reduction", "all"}:
        raise ValueError(f"Unsupported summary task: {task}")

    outputs_dir = Path(config.get("outputs_dir", "outputs"))
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    displayed: Dict[str, list[str]] = {}

    if task in {"regression", "all"}:
        print("\n================ TASK A: REGRESSION (ADR) ================")
        found = []
        if _print_csv_if_exists(
            outputs_dir / "regression_results.csv",
            "Regression Validation Comparison (Baseline vs. Tuned)",
            columns=["model", "config", "val_mae", "val_rmse", "val_r2", "cv_rmse_mean", "train_time_sec"],
        ):
            found.append("regression_results.csv")
        if _print_csv_if_exists(
            outputs_dir / "regression_test_results.csv",
            "Regression Final Held-Out Test Results",
        ):
            found.append("regression_test_results.csv")
        if _print_json_if_exists(
            artifacts_dir / "regression_best_params.json",
            "Regression Best Hyperparameters",
        ):
            found.append("regression_best_params.json")
        displayed["regression"] = found

    if task in {"classification", "all"}:
        print("\n============== TASK B: CLASSIFICATION (IsCanceled) ==============")
        cls_dir = outputs_dir / "classification"
        found = []
        if _print_csv_if_exists(
            cls_dir / "classification_all_models_comparison.csv",
            "Classification Validation Comparison (Baseline vs. Tuned)",
        ):
            found.append("classification_all_models_comparison.csv")
        if _print_csv_if_exists(
            cls_dir / "classification_final_test_metrics.csv",
            "Classification Final Held-Out Test Results",
        ):
            found.append("classification_final_test_metrics.csv")
        if _print_json_if_exists(
            cls_dir / "classification_best_params.json",
            "Classification Best Hyperparameters",
        ):
            found.append("classification_best_params.json")
        displayed["classification"] = found

    if task in {"clustering", "all"}:
        print("\n================ TASK C: CLUSTERING ================")
        clu_dir = outputs_dir / "clustering"
        found = []
        if _print_csv_if_exists(
            clu_dir / "clustering_comparison.csv",
            "Clustering Baseline vs. Optimized Comparison",
            columns=["algorithm", "configuration", "n_clusters", "silhouette", "davies_bouldin", "calinski_harabasz", "fit_seconds"],
        ):
            found.append("clustering_comparison.csv")
        elif _print_csv_if_exists(
            clu_dir / "baseline_metrics.csv",
            "Clustering Baseline Metrics",
        ):
            found.append("baseline_metrics.csv")
        if _print_json_if_exists(
            clu_dir / "clustering_best_params.json",
            "Clustering Best Parameters",
        ):
            found.append("clustering_best_params.json")
        displayed["clustering"] = found

    if task in {"dim_reduction", "all"}:
        print("\n================ PCA & LDA EXPERIMENTS ================")
        dr_dir = outputs_dir / "dim_reduction"
        found = []
        if _print_csv_if_exists(
            dr_dir / "classification_dim_reduction_comparison.csv",
            "Classification: Original vs. PCA vs. LDA",
            columns=["model", "feature_space", "n_features", "accuracy", "f1", "roc_auc", "pr_auc", "fit_seconds"],
        ):
            found.append("classification_dim_reduction_comparison.csv")
        if _print_csv_if_exists(
            dr_dir / "regression_dim_reduction_comparison.csv",
            "Regression: Original vs. PCA",
            columns=["model", "feature_space", "n_features", "mae", "rmse", "r2", "fit_seconds"],
        ):
            found.append("regression_dim_reduction_comparison.csv")
        if _print_json_if_exists(
            dr_dir / "dim_reduction_summary.json",
            "PCA/LDA Retained Components & Variance Summary",
        ):
            found.append("dim_reduction_summary.json")
        displayed["dim_reduction"] = found

    # Local saved artifact status for live demonstration
    print("\n================ SAVED INFERENCE ARTIFACTS ================")
    expected_artifacts = [
        "regression_best.joblib",
        "preprocessor_classification.joblib",
        "model_classification_best.joblib",
        "clustering_best.joblib",
        "pca_classification.joblib",
        "lda_classification.joblib",
        "pca_regression.joblib",
    ]
    artifact_status = {}
    for name in expected_artifacts:
        exists = (artifacts_dir / name).is_file()
        artifact_status[name] = exists
        status = "READY" if exists else "MISSING"
        print(f"  [{status:7s}] {artifacts_dir / name}")

    return {"displayed": displayed, "artifacts": artifact_status}
