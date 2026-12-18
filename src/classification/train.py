"""Training workflows for baseline classification models."""

from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from src.classification.evaluate import (
    compute_classification_metrics,
    format_metrics_table,
    plot_confusion_matrix,
)
from src.classification.models import get_baseline_models
from src.data.loader import load_config
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.splits import split_classification


def train_baseline_classification(
    task: str = "classification",
    config: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
) -> pd.DataFrame:
    """Train baseline classifiers, compare them on validation data, and save results."""
    # This workflow is specifically for predicting the classification target.
    if task != "classification":
        raise ValueError(f"Baseline classification train called for task: {task}")

    # Load project settings unless a caller (such as a test) supplied its own.
    if config is None:
        config = load_config()

    random_seed = int(config.get("random_seed", 42))
    cleaned_data_path = config["cleaned_data_path"]
    data = pd.read_csv(cleaned_data_path)

    # Keep the test split out of baseline training and model comparisons.
    training_features, validation_features, _, training_labels, validation_labels, _ = (
        split_classification(data, config)
    )

    # Learn preprocessing rules from training rows only, then apply those same
    # rules to validation rows so information from validation cannot leak in.
    preprocessor = build_preprocessor("classification", config)
    transformed_training_features = preprocessor.fit_transform(training_features)
    transformed_validation_features = preprocessor.transform(validation_features)

    # Start with untuned models so their results can later be compared with tuned ones.
    models = get_baseline_models(random_seed=random_seed)
    results = {}

    # Keep generated models and reports in the configured project locations.
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "classification"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Reuse this fitted preprocessor later when making predictions on new bookings.
    if save_artifacts:
        joblib.dump(preprocessor, artifacts_dir / "preprocessor_classification.joblib")

    for name, model in models.items():
        print(f"Training baseline: {name}...")
        # Estimate training performance using three train-only folds. Cloning
        # ensures cross-validation does not alter the model fitted below.
        cv_f1 = float(
            cross_val_score(
                clone(model),
                transformed_training_features,
                training_labels,
                cv=3,
                scoring="f1",
                n_jobs=-1,
            ).mean()
        )

        # Fit on all training rows and record how long the fit takes.
        started = perf_counter()
        model.fit(transformed_training_features, training_labels)
        fit_seconds = perf_counter() - started

        # Check the model against held-out validation rows, not the training rows.
        predicted_labels = model.predict(transformed_validation_features)
        positive_class_probabilities = None
        if hasattr(model, "predict_proba"):
            #     0                 1
            # [prob negative][prob positive]
            positive_class_probabilities = model.predict_proba(
                transformed_validation_features
            )[:, 1]

        # Save the validation scores together with the cross-validation score.
        metrics = compute_classification_metrics(
            validation_labels, predicted_labels, positive_class_probabilities
        )
        metrics["cv_f1"] = cv_f1
        metrics["fit_seconds"] = fit_seconds
        results[f"{name}_baseline"] = metrics

        # A confusion matrix counts correct and incorrect predictions per class.
        plot_confusion_matrix(
            validation_labels,
            predicted_labels,
            model_name=f"{name}_baseline",
            output_path=outputs_dir / f"cm_{name}_baseline.png",
        )

        # Save each fitted baseline separately so it can be inspected or reused.
        if save_artifacts:
            joblib.dump(model, artifacts_dir / f"model_classification_{name}_baseline.joblib")

    # Present model scores as a table and keep a CSV copy for later evaluation.
    report_df = format_metrics_table(results)
    print("\n--- Baseline Validation Performance ---")
    print(report_df.to_string())

    report_df.to_csv(outputs_dir / "classification_baseline_metrics.csv")
    return report_df