"""Model definitions, factories, and search spaces for Task C clustering."""

from typing import Any, Dict

from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture


DEFAULT_CLUSTER_COUNT = 5
CLUSTERING_ALGORITHMS = ("kmeans", "agglomerative", "gmm")
AGGLOMERATIVE_SAMPLE_SIZE = 5_000


def get_baseline_models(
    random_seed: int = 42,
    n_clusters: int = DEFAULT_CLUSTER_COUNT,
) -> Dict[str, Any]:
    """Return untuned baseline clustering algorithms.

    Each algorithm uses a fixed, pre-declared cluster count and default
    settings. No supervised labels are used to configure or select baselines.
    """
    return {
        "kmeans": KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=10,
            max_iter=300,
            random_state=random_seed,
        ),
        "agglomerative": AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",
        ),
        "gmm": GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            n_init=3,
            random_state=random_seed,
        ),
    }


def build_clustering_model(
    algorithm: str,
    params: Dict[str, Any],
    random_seed: int = 42,
) -> Any:
    """Instantiate a clustering estimator from an algorithm name and parameter dict."""
    if algorithm == "kmeans":
        return KMeans(
            n_clusters=int(params["n_clusters"]),
            init=str(params.get("init", "k-means++")),
            n_init=int(params.get("n_init", 20)),
            max_iter=int(params.get("max_iter", 300)),
            random_state=random_seed,
        )
    if algorithm == "agglomerative":
        return AgglomerativeClustering(
            n_clusters=int(params["n_clusters"]),
            linkage=str(params.get("linkage", "ward")),
        )
    if algorithm == "gmm":
        return GaussianMixture(
            n_components=int(params["n_components"]),
            covariance_type=str(params.get("covariance_type", "full")),
            n_init=int(params.get("n_init", 3)),
            random_state=random_seed,
        )
    raise ValueError(
        f"Unsupported algorithm {algorithm!r}; expected one of "
        f"{', '.join(CLUSTERING_ALGORITHMS)}."
    )


def get_clustering_search_space(algorithm: str) -> list[Dict[str, Any]]:
    """Return the documented unsupervised hyperparameter grid for an algorithm."""
    if algorithm == "kmeans":
        return [
            {"n_clusters": k, "init": init, "n_init": 20}
            for k in (3, 4, 5, 6, 7, 8)
            for init in ("k-means++", "random")
        ]
    if algorithm == "agglomerative":
        return [
            {"n_clusters": k, "linkage": linkage}
            for k in (3, 4, 5, 6, 7, 8)
            for linkage in ("ward", "complete", "average")
        ]
    if algorithm == "gmm":
        return [
            {"n_components": k, "covariance_type": cov_type, "n_init": 3}
            for k in (3, 4, 5, 6, 7, 8)
            for cov_type in ("full", "tied", "diag")
        ]
    raise ValueError(
        f"Unsupported algorithm {algorithm!r}; expected one of "
        f"{', '.join(CLUSTERING_ALGORITHMS)}."
    )
