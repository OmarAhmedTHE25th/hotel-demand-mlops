"""Milestone 2 clustering workflow for Task C (baseline + unsupervised tuning)."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.clustering.evaluate import (
    build_cluster_profiles,
    compute_clustering_metrics,
    evaluate_k_range,
    plot_clustering_comparison,
    plot_dendrogram,
    plot_k_diagnostics,
    plot_pca_clusters,
    sample_representative_indices,
)
from src.clustering.models import (
    AGGLOMERATIVE_SAMPLE_SIZE,
    CLUSTERING_ALGORITHMS,
    DEFAULT_CLUSTER_COUNT,
    build_clustering_model,
    get_baseline_models,
    get_clustering_search_space,
)
from src.data.loader import load_config
from src.features.feature_sets import get_features
from src.preprocessing.pipeline import build_preprocessor


SILHOUETTE_SAMPLE_SIZE = 10_000
K_DIAGNOSTIC_RANGE = range(2, 11)


def _load_clustering_population(
    config: Dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], Path]:
    """Load cleaned H2 data and strictly validate unsupervised feature selection."""
    cleaned_path = Path(config["cleaned_data_path"])
    if not cleaned_path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{cleaned_path}'. Run 'main.py clean' first."
        )
    data = pd.read_csv(cleaned_path)

    features = get_features("clustering", config)
    leaked = sorted({"IsCanceled", "ADR"}.intersection(features))
    if leaked:
        raise ValueError(
            f"Supervised outcome columns must not be clustering inputs: {leaked}"
        )
    X_raw = data.loc[:, features].copy()
    return data, X_raw, features, cleaned_path


def _fit_and_score_algorithm(
    algorithm: str,
    model: Any,
    transformed_full: np.ndarray,
    X_raw_full: pd.DataFrame,
    adr_full: pd.Series,
    random_seed: int,
    agglomerative_indices: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Dict[str, Any], pd.Series, pd.DataFrame, np.ndarray, str]:
    """Fit one clustering estimator and compute internal metrics and profiles."""
    if algorithm == "agglomerative":
        if agglomerative_indices is None:
            agglomerative_indices = sample_representative_indices(
                X_raw_full,
                sample_size=AGGLOMERATIVE_SAMPLE_SIZE,
                random_seed=random_seed,
            )
        X_fit = transformed_full[agglomerative_indices]
        X_raw_fit = X_raw_full.iloc[agglomerative_indices].reset_index(drop=True)
        adr_fit = adr_full.iloc[agglomerative_indices].reset_index(drop=True)
        sample_strategy = (
            f"stratified_sample_n={len(agglomerative_indices)}_by_MarketSegment"
        )
    else:
        X_fit = transformed_full
        X_raw_fit = X_raw_full
        adr_fit = adr_full
        sample_strategy = f"full_dataset_n={len(transformed_full)}"

    started = perf_counter()
    labels = model.fit_predict(X_fit)
    fit_seconds = perf_counter() - started

    inertia = float(model.inertia_) if hasattr(model, "inertia_") else None
    metrics, sizes = compute_clustering_metrics(
        X_fit,
        labels,
        inertia=inertia,
        sample_size=SILHOUETTE_SAMPLE_SIZE,
        random_seed=random_seed,
    )
    metrics["fit_seconds"] = fit_seconds
    metrics["sample_strategy"] = sample_strategy
    profiles = build_cluster_profiles(X_raw_fit, labels, adr=adr_fit)
    return labels, metrics, sizes, profiles, X_fit, sample_strategy


def _extract_model_params(algorithm: str, model: Any) -> Dict[str, Any]:
    """Return a JSON-serializable summary of key hyperparameters for a model."""
    if algorithm == "kmeans":
        return {
            "n_clusters": int(model.n_clusters),
            "init": str(model.init),
            "n_init": int(model.n_init),
        }
    if algorithm == "agglomerative":
        return {
            "n_clusters": int(model.n_clusters),
            "linkage": str(model.linkage),
        }
    if algorithm == "gmm":
        return {
            "n_components": int(model.n_components),
            "covariance_type": str(model.covariance_type),
            "n_init": int(model.n_init),
        }
    return {}


def train_baseline_clustering(
    algorithm: str = "kmeans",
    n_clusters: int = DEFAULT_CLUSTER_COUNT,
    config: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
) -> pd.DataFrame:
    """Fit one or all untuned clustering algorithms on the cleaned population.

    The workflow is genuinely unsupervised: no supervised target (neither
    ``IsCanceled`` nor ``ADR``) is used to fit preprocessing, fit the model, or
    choose the cluster count.
    """
    if config is None:
        config = load_config()

    random_seed = int(config.get("random_seed", 42))
    algorithms: Sequence[str] = (
        CLUSTERING_ALGORITHMS if algorithm == "all" else (algorithm,)
    )
    models = get_baseline_models(random_seed=random_seed, n_clusters=n_clusters)
    for alg in algorithms:
        if alg not in models:
            raise ValueError(
                f"Unsupported algorithm {alg!r}; expected one of "
                f"{', '.join(CLUSTERING_ALGORITHMS)} or 'all'."
            )

    data, X_raw, features, cleaned_path = _load_clustering_population(config)
    preprocessor = build_preprocessor("clustering", config, scale=True)
    transformed = preprocessor.fit_transform(X_raw)
    agglom_idx = sample_representative_indices(
        X_raw, sample_size=AGGLOMERATIVE_SAMPLE_SIZE, random_seed=random_seed
    )

    output_dir = Path(config.get("outputs_dir", "outputs")) / "clustering"
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for alg in algorithms:
        model = models[alg]
        labels, metrics, sizes, profiles, X_fit, sample_strategy = (
            _fit_and_score_algorithm(
                algorithm=alg,
                model=model,
                transformed_full=transformed,
                X_raw_full=X_raw,
                adr_full=data["ADR"],
                random_seed=random_seed,
                agglomerative_indices=agglom_idx,
            )
        )
        row = {
            "algorithm": alg,
            "configuration": "untuned_baseline",
            "hyperparameters": json.dumps(_extract_model_params(alg, model), sort_keys=True),
            **metrics,
        }
        rows.append(row)

        profiles.to_csv(output_dir / f"cluster_profiles_{alg}_baseline.csv", index=False)
        plot_pca_clusters(
            X_fit,
            labels,
            output_path=output_dir / f"pca_clusters_{alg}_baseline.png",
            random_seed=random_seed,
            title=f"{alg.upper()} baseline clusters (2D PCA projection)",
        )
        if alg == "agglomerative":
            plot_dendrogram(
                X_fit,
                output_path=output_dir / "agglomerative_dendrogram.png",
                method=str(model.linkage),
                random_seed=random_seed,
            )

        if alg == "kmeans":
            pd.DataFrame([row]).to_csv(output_dir / "baseline_metrics.csv", index=False)
            sizes.to_frame().to_csv(output_dir / "cluster_sizes.csv")
            profiles.to_csv(output_dir / "cluster_profiles.csv", index=False)
            diagnostics = evaluate_k_range(
                transformed,
                k_values=K_DIAGNOSTIC_RANGE,
                random_seed=random_seed,
                sample_size=SILHOUETTE_SAMPLE_SIZE,
            )
            diagnostics.to_csv(output_dir / "k_diagnostics.csv", index=False)
            plot_pca_clusters(
                transformed,
                labels,
                output_path=output_dir / "pca_clusters.png",
                random_seed=random_seed,
            )
            plot_k_diagnostics(diagnostics, output_dir / "k_diagnostics.png")

            metadata = {
                "task": "clustering",
                "algorithm": alg,
                "configuration": "untuned_baseline",
                "evaluation_population": sample_strategy,
                "supervised_targets_used": False,
                "final_test_set_scored": False,
                "n_clusters": int(n_clusters),
                "n_samples": int(len(X_fit)),
                "n_transformed_features": int(transformed.shape[1]),
                "features": features,
                "excluded_from_clustering": ["ADR", "IsCanceled"],
                "silhouette_sample_size": min(SILHOUETTE_SAMPLE_SIZE, len(X_fit)),
                "k_diagnostic_range": list(K_DIAGNOSTIC_RANGE),
                "fit_seconds": metrics["fit_seconds"],
                "config": config,
                "cleaned_data_sha256": hashlib.sha256(cleaned_path.read_bytes()).hexdigest(),
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            }
            (output_dir / "run_metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )

        if save_artifacts:
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
            joblib.dump(pipeline, artifacts_dir / f"clustering_{alg}_baseline.joblib")

    metrics_df = pd.DataFrame(rows)
    if len(algorithms) > 1:
        metrics_df.to_csv(output_dir / "baseline_all_metrics.csv", index=False)
    print("\n--- Untuned Clustering Baseline Metrics ---")
    print(metrics_df.to_string(index=False))
    print(f"\nResults written to: {output_dir}")
    return metrics_df


def optimize_clustering(
    algorithm: str = "all",
    config: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
) -> pd.DataFrame:
    """Run baseline vs. unsupervised hyperparameter optimization for Task C.

    Optimization criterion: maximize Silhouette Score (primary) and minimize
    Davies-Bouldin Index (tie-breaker). No supervised labels (IsCanceled, ADR)
    are ever inspected during parameter search.
    """
    if config is None:
        config = load_config()

    random_seed = int(config.get("random_seed", 42))
    algorithms: Sequence[str] = (
        CLUSTERING_ALGORITHMS if algorithm == "all" else (algorithm,)
    )
    for alg in algorithms:
        if alg not in CLUSTERING_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm {alg!r}; expected one of "
                f"{', '.join(CLUSTERING_ALGORITHMS)} or 'all'."
            )

    data, X_raw, features, cleaned_path = _load_clustering_population(config)
    preprocessor = build_preprocessor("clustering", config, scale=True)
    transformed = preprocessor.fit_transform(X_raw)
    agglom_idx = sample_representative_indices(
        X_raw, sample_size=AGGLOMERATIVE_SAMPLE_SIZE, random_seed=random_seed
    )

    output_dir = Path(config.get("outputs_dir", "outputs")) / "clustering"
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if save_artifacts:
        joblib.dump(preprocessor, artifacts_dir / "preprocessor_clustering.joblib")

    baselines = get_baseline_models(
        random_seed=random_seed, n_clusters=DEFAULT_CLUSTER_COUNT
    )

    comparison_rows: list[Dict[str, Any]] = []
    search_rows: list[Dict[str, Any]] = []
    best_params_summary: Dict[str, Any] = {}
    best_predictive_score = -np.inf
    best_predictive_pipeline = None
    best_predictive_name = None

    for alg in algorithms:
        # 1. Baseline evaluation
        base_model = baselines[alg]
        base_labels, base_metrics, _, base_profiles, X_base, _ = (
            _fit_and_score_algorithm(
                algorithm=alg,
                model=base_model,
                transformed_full=transformed,
                X_raw_full=X_raw,
                adr_full=data["ADR"],
                random_seed=random_seed,
                agglomerative_indices=agglom_idx,
            )
        )
        base_params = _extract_model_params(alg, base_model)
        comparison_rows.append(
            {
                "algorithm": alg,
                "configuration": "baseline",
                "hyperparameters": json.dumps(base_params, sort_keys=True),
                **base_metrics,
            }
        )
        base_profiles.to_csv(
            output_dir / f"cluster_profiles_{alg}_baseline.csv", index=False
        )
        if save_artifacts:
            base_pipe = Pipeline([("preprocessor", preprocessor), ("model", base_model)])
            joblib.dump(base_pipe, artifacts_dir / f"clustering_{alg}_baseline.joblib")

        # 2. Systematic unsupervised hyperparameter search
        search_space = get_clustering_search_space(alg)
        best_trial: Optional[Dict[str, Any]] = None
        best_model = None
        best_labels = None
        best_profiles = None
        best_X_fit = None

        for trial_idx, params in enumerate(search_space, start=1):
            candidate = build_clustering_model(alg, params, random_seed=random_seed)
            try:
                labels, metrics, _, profiles, X_fit, _ = _fit_and_score_algorithm(
                    algorithm=alg,
                    model=candidate,
                    transformed_full=transformed,
                    X_raw_full=X_raw,
                    adr_full=data["ADR"],
                    random_seed=random_seed,
                    agglomerative_indices=agglom_idx,
                )
            except ValueError:
                continue

            trial_record = {
                "algorithm": alg,
                "trial": trial_idx,
                "hyperparameters": json.dumps(params, sort_keys=True),
                **metrics,
            }
            search_rows.append(trial_record)

            # Unsupervised selection criterion: highest Silhouette, lowest Davies-Bouldin
            is_better = best_trial is None or (
                metrics["silhouette"],
                -metrics["davies_bouldin"],
            ) > (
                best_trial["silhouette"],
                -best_trial["davies_bouldin"],
            )
            if is_better:
                best_trial = {"params": params, **metrics}
                best_model = candidate
                best_labels = labels
                best_profiles = profiles
                best_X_fit = X_fit

        if best_trial is None or best_model is None or best_labels is None:
            raise RuntimeError(f"Clustering optimization produced no valid model for {alg}.")

        opt_row = {
            "algorithm": alg,
            "configuration": "optimized",
            "hyperparameters": json.dumps(best_trial["params"], sort_keys=True),
            "n_samples": best_trial["n_samples"],
            "n_clusters": best_trial["n_clusters"],
            "inertia": best_trial["inertia"],
            "silhouette": best_trial["silhouette"],
            "davies_bouldin": best_trial["davies_bouldin"],
            "calinski_harabasz": best_trial["calinski_harabasz"],
            "fit_seconds": best_trial["fit_seconds"],
            "sample_strategy": best_trial["sample_strategy"],
        }
        comparison_rows.append(opt_row)
        best_params_summary[alg] = {
            "optimization_criterion": "maximize silhouette_score (tie-break: minimize davies_bouldin)",
            "supervised_targets_used": False,
            "best_params": best_trial["params"],
            "silhouette": best_trial["silhouette"],
            "davies_bouldin": best_trial["davies_bouldin"],
            "calinski_harabasz": best_trial["calinski_harabasz"],
            "fit_seconds": best_trial["fit_seconds"],
            "sample_strategy": best_trial["sample_strategy"],
        }

        assert best_profiles is not None and best_X_fit is not None
        best_profiles.to_csv(
            output_dir / f"cluster_profiles_{alg}_optimized.csv", index=False
        )
        plot_pca_clusters(
            best_X_fit,
            best_labels,
            output_path=output_dir / f"pca_clusters_{alg}_optimized.png",
            random_seed=random_seed,
            title=f"{alg.upper()} optimized clusters (k={best_trial['n_clusters']}, 2D PCA)",
        )
        if alg == "agglomerative":
            plot_dendrogram(
                best_X_fit,
                output_path=output_dir / "agglomerative_dendrogram.png",
                method=str(best_trial["params"].get("linkage", "ward")),
                random_seed=random_seed,
            )

        opt_pipe = Pipeline([("preprocessor", preprocessor), ("model", best_model)])
        if save_artifacts:
            joblib.dump(opt_pipe, artifacts_dir / f"clustering_{alg}_optimized.joblib")

        if hasattr(best_model, "predict") and best_trial["silhouette"] > best_predictive_score:
            best_predictive_score = best_trial["silhouette"]
            best_predictive_pipeline = opt_pipe
            best_predictive_name = alg

    comparison_df = pd.DataFrame(comparison_rows)
    search_df = pd.DataFrame(search_rows)

    comparison_df.to_csv(output_dir / "clustering_comparison.csv", index=False)
    search_df.to_csv(output_dir / "clustering_search_results.csv", index=False)
    (output_dir / "clustering_best_params.json").write_text(
        json.dumps(best_params_summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_clustering_comparison(
        comparison_df, output_dir / "clustering_baseline_vs_optimized.png"
    )

    if save_artifacts and best_predictive_pipeline is not None:
        joblib.dump(best_predictive_pipeline, artifacts_dir / "clustering_best.joblib")

    metadata = {
        "task": "clustering",
        "algorithms": list(algorithms),
        "optimization_criterion": "maximize silhouette_score (tie-break: minimize davies_bouldin)",
        "supervised_targets_used": False,
        "final_test_set_scored": False,
        "selected_predictive_algorithm": best_predictive_name,
        "n_full_samples": int(len(transformed)),
        "agglomerative_sample_size": int(len(agglom_idx)),
        "n_transformed_features": int(transformed.shape[1]),
        "features": features,
        "excluded_from_clustering": ["ADR", "IsCanceled"],
        "cleaned_data_sha256": hashlib.sha256(cleaned_path.read_bytes()).hexdigest(),
    }
    (output_dir / "optimization_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== Task C Clustering: Baseline vs. Optimized Comparison ===")
    print(
        comparison_df[
            [
                "algorithm",
                "configuration",
                "n_clusters",
                "silhouette",
                "davies_bouldin",
                "calinski_harabasz",
                "fit_seconds",
            ]
        ].to_string(index=False)
    )
    print(f"\nClustering outputs written to: {output_dir}")
    if save_artifacts and best_predictive_name is not None:
        print(
            f"Best predictive clustering pipeline ({best_predictive_name}) saved to: "
            f"{artifacts_dir / 'clustering_best.joblib'}"
        )
    return comparison_df
