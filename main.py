"""Command-line entry point for the CSE382 project."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from src.regression.train import train_regression, tune_regression
from src.regression.models import REGRESSION_MODELS
from src.classification.train import train_baseline_classification
from src.clustering.models import CLUSTERING_ALGORITHMS
from src.clustering.train import optimize_clustering, train_baseline_clustering
from src.tuning.classification import tune_classification
from src.data.cleaning import clean_data
from src.data.eda import run_eda
from src.data.loader import load_config, load_h2
from src.features.dim_reduction import run_dim_reduction_experiments
from src.features.feature_sets import (
    REGRESSION_FEATURES,
    get_features,
    print_feature_report,
)
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.splits import split_classification, split_regression
from src.classification.select_and_test import evaluate_final_classification
from src.evaluation.regression_eval import evaluate_regression_test
from src.preprocessing.pipeline import (
    HIGH_CARDINALITY_CATEGORICALS,
    LOW_CARDINALITY_CATEGORICALS,
)

def analyze_data() -> None:
    """Load the hotel booking data and print a basic dataset summary."""
    data = load_h2()
    print(f"Shape: {data.shape}")
    print("\nDtypes:")
    print(data.dtypes)
    print("\nMissing values per column:")
    print(data.isna().sum())


def clean_dataset() -> None:
    """Print ADR distribution details and save the rule-cleaned dataset."""
    config = load_config()
    data = load_h2()
    print("ADR quantiles:")
    print(data["ADR"].quantile([0.50, 0.95, 0.99, 0.999]))
    print("\nTop 10 largest ADR values:")
    print(data["ADR"].nlargest(10).to_string(index=False))
    print(f"\nConfigured adr_max for later regression filtering: {config['adr_max']}")

    cleaned = clean_data(data)
    output_path = config["cleaned_data_path"]
    output_directory = Path(output_path).parent
    output_directory.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to: {output_path}")


def split_dataset(task: str) -> None:
    """Load cleaned data and create reproducible splits for a task."""
    config = load_config()
    data = pd.read_csv(config["cleaned_data_path"])
    split_function = (
        split_classification if task == "classification" else split_regression
    )
    split_function(data, config)


def preprocess_dataset(task: str) -> None:
    """Fit preprocessing on training data and report transformed shapes."""
    config = load_config()
    data = pd.read_csv(config["cleaned_data_path"])

    if task == "classification":
        X_train, X_val, X_test, _, _, _ = split_classification(data, config)
    elif task == "regression":
        X_train, X_val, X_test, _, _, _ = split_regression(data, config)
    else:
        X_train = data.loc[:, get_features(task, config)].copy()
        X_val = X_train.copy()
        X_test = X_train.copy()

    preprocessor = build_preprocessor(task, config)
    train_transformed = preprocessor.fit_transform(X_train)
    val_transformed = preprocessor.transform(X_val)
    test_transformed = preprocessor.transform(X_test)

    print(f"Transformed train shape: {train_transformed.shape}")
    print(f"Transformed validation shape: {val_transformed.shape}")
    print(f"Transformed test shape: {test_transformed.shape}")
    print(f"Number of features: {train_transformed.shape[1]}")
    no_nan = not (
        pd.isna(train_transformed).any()
        or pd.isna(val_transformed).any()
        or pd.isna(test_transformed).any()
    )
    print(
        f"No NaN in transformed data: {no_nan}"
    )

    artifacts_dir = Path(config["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path = artifacts_dir / f"preprocessor_{task}.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Fitted preprocessor saved to: {preprocessor_path}")

def train_dispatcher(task: str, model: str = "all") -> None:
    if task == "classification":
        train_baseline_classification(task)
    elif task == "regression":
        train_regression(model=model)
    else:
        raise ValueError(f"Unknown task: {task}")


def tune_dispatcher(task: str, model: str = "all") -> None:
    if task == "classification":
        tune_classification(task)
    elif task == "regression":
        tune_regression(model=model)
    else:
        raise ValueError(f"Unknown task: {task}")


def evaluate_dispatcher(task: str, model: str = "all") -> None:
    if task == "classification":
        evaluate_final_classification()
    elif task == "regression":
        model_names = list(REGRESSION_MODELS) if model == "all" else [model]
        evaluate_regression_test(model_names, load_config())
    else:
        raise ValueError(f"Unknown task: {task}")


def predict_regression(json_path: Optional[str] = None) -> None:
    """Predict ADR from one raw booking without fitting or modifying a model."""
    config = load_config()
    required_features = get_features("regression", config)
    input_fields = list(REGRESSION_FEATURES)
    if json_path:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("The prediction JSON file must contain one booking object.")
        missing = [feature for feature in input_fields if feature not in payload]
        if missing:
            raise ValueError(f"Prediction JSON is missing fields: {missing}")
        booking = {feature: payload[feature] for feature in input_fields}
    else:
        booking = {}
        categorical = set(
            LOW_CARDINALITY_CATEGORICALS + HIGH_CARDINALITY_CATEGORICALS
        )
        for feature in input_fields:
            value = input(f"{feature}: ").strip()
            if value == "":
                booking[feature] = np.nan
            elif feature in categorical:
                booking[feature] = value
            else:
                try:
                    booking[feature] = float(value)
                except ValueError as error:
                    raise ValueError(
                        f"{feature} must be a number or left blank."
                    ) from error

    if not set(required_features).issubset(booking):
        raise ValueError("Prediction input does not contain all configured model fields.")
    categorical = set(
        LOW_CARDINALITY_CATEGORICALS + HIGH_CARDINALITY_CATEGORICALS
    )
    for feature in input_fields:
        value = booking[feature]
        if value is None or value == "":
            booking[feature] = np.nan
        elif feature in categorical:
            booking[feature] = str(value)
        else:
            try:
                booking[feature] = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{feature} must be a number or null.") from error

    artifact = Path(config.get("artifacts_dir", "artifacts")) / "regression_best.joblib"
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Selected regression pipeline not found: {artifact}. "
            "Run train and tune before prediction."
        )
    pipeline = joblib.load(artifact)
    prediction = float(pipeline.predict(pd.DataFrame([booking]))[0])
    print(f"Predicted ADR: {prediction:.2f}")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser; future project commands can be added here."""
    parser = argparse.ArgumentParser(description="CSE382 City Hotel ML project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Print a basic summary of the H2 dataset"
    )
    analyze_parser.set_defaults(handler=analyze_data)

    eda_parser = subparsers.add_parser(
        "eda", help="Run exploratory data analysis and save figures"
    )
    eda_parser.set_defaults(handler=run_eda)

    clean_parser = subparsers.add_parser(
        "clean", help="Apply deterministic cleaning rules and save the result"
    )
    clean_parser.set_defaults(handler=clean_dataset)

    features_parser = subparsers.add_parser(
        "features", help="Print task feature sets and leakage documentation"
    )
    features_parser.set_defaults(handler=lambda: print_feature_report(load_config()))

    split_parser = subparsers.add_parser(
        "split", help="Create reproducible train/validation/test splits"
    )
    split_parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        required=True,
        help="Prediction task to split",
    )
    split_parser.set_defaults(handler=split_dataset)

    preprocess_parser = subparsers.add_parser(
        "preprocess", help="Fit task preprocessing on training data"
    )
    preprocess_parser.add_argument(
        "--task",
        choices=("classification", "regression", "clustering"),
        required=True,
        help="Task-specific preprocessor to fit",
    )
    preprocess_parser.set_defaults(handler=preprocess_dataset)

    train_parser = subparsers.add_parser(
        "train", help="Train classification or regression models"
    )
    train_parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        required=True,
        help="Task to train",
    )
    train_parser.add_argument(
        "--model",
        choices=(*REGRESSION_MODELS, "all"),
        default="all",
        help="Regression model to train",
    )
    train_parser.set_defaults(handler=train_dispatcher)
    
    tune_parser = subparsers.add_parser(
        "tune", help="Tune classification or regression models"
    )
    tune_parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        required=True,
        help="Task to tune",
    )
    tune_parser.add_argument(
        "--model",
        choices=(*REGRESSION_MODELS, "all"),
        default="all",
        help="Regression model to tune",
    )
    tune_parser.set_defaults(handler=tune_dispatcher)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate final models and report test metrics"
    )
    eval_parser.add_argument(
        "--task",
        choices=("classification", "regression"),
        required=True,
        help="Task to evaluate",
    )
    eval_parser.add_argument(
        "--model",
        choices=(*REGRESSION_MODELS, "all"),
        default="all",
        help="Regression model to evaluate",
    )
    eval_parser.set_defaults(handler=evaluate_dispatcher)

    predict_parser = subparsers.add_parser(
        "predict", help="Predict ADR using the selected saved pipeline"
    )
    predict_parser.add_argument(
        "--task",
        choices=("regression",),
        required=True,
        help="Prediction task",
    )
    predict_parser.add_argument(
        "--json",
        dest="json_path",
        help="JSON file containing one raw booking object",
    )
    predict_parser.set_defaults(handler=predict_regression)

    cluster_parser = subparsers.add_parser(
        "cluster", help="Run baseline or optimized clustering on the cleaned booking population"
    )
    cluster_parser.add_argument(
        "--algorithm",
        choices=(*CLUSTERING_ALGORITHMS, "all"),
        default="kmeans",
        help="Clustering algorithm to run (or 'all')",
    )
    cluster_parser.add_argument(
        "--clusters",
        type=int,
        default=5,
        help="Number of clusters for the untuned baseline",
    )
    cluster_parser.add_argument(
        "--optimize",
        action="store_true",
        help="Run baseline vs. unsupervised hyperparameter optimization",
    )
    cluster_parser.set_defaults(handler=train_baseline_clustering)

    dim_parser = subparsers.add_parser(
        "dim-reduction",
        help="Run PCA and LDA dimensionality reduction experiments",
    )
    dim_parser.add_argument(
        "--task",
        choices=("classification", "regression", "all"),
        default="all",
        help="Task(s) to evaluate with PCA/LDA",
    )
    dim_parser.add_argument(
        "--variance",
        type=float,
        default=0.95,
        help="Target cumulative explained variance for PCA (default: 0.95)",
    )
    dim_parser.set_defaults(handler=run_dim_reduction_experiments)

    return parser






def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse command-line arguments and run the selected command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"split", "preprocess"}:
        args.handler(args.task)
    elif args.command in {"train", "tune", "evaluate"}:
        args.handler(args.task, args.model)
    elif args.command == "predict":
        args.handler(args.json_path)
    elif args.command == "cluster":
        if args.optimize:
            optimize_clustering(algorithm=args.algorithm)
        else:
            args.handler(algorithm=args.algorithm, n_clusters=args.clusters)
    elif args.command == "dim-reduction":
        args.handler(task=args.task, variance_threshold=args.variance)
    else:
        args.handler()

if __name__ == "__main__":
    main()
