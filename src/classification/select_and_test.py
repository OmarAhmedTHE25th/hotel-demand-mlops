"""Evaluate candidate models and test set performance for Task B."""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import pandas as pd

from src.classification.evaluate import (
    compute_classification_metrics,
    format_metrics_table,
    plot_confusion_matrix,
    plot_roc_pr_curves,
)
from src.data.loader import load_config
from src.preprocessing.splits import split_classification


def evaluate_final_classification(config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Select a model using validation scores, then evaluate it once on the test set."""
    # Load settings and locate the score reports and saved model files.
    if config is None:
        config = load_config()

    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "classification"
    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))

    baseline_csv = outputs_dir / "classification_baseline_metrics.csv"
    tuned_csv = outputs_dir / "classification_tuned_metrics.csv"

    # Evaluation requires both baseline and tuned comparisons to have been run.
    if not baseline_csv.is_file() or not tuned_csv.is_file():
        raise FileNotFoundError(
            "Run 'main.py train --task classification' and 'main.py tune --task classification' first.")

    # Combine the two validation reports so every candidate is ranked together.
    df_base = pd.read_csv(baseline_csv, index_col=0)
    df_tuned = pd.read_csv(tuned_csv, index_col=0)
    combined = pd.concat([df_base, df_tuned])
    sort_keys = [col for col in ["roc_auc", "pr_auc", "f1"] if col in combined.columns]
    comparison = combined.sort_values(by=sort_keys, ascending=False)

    print("\n=== All Classification Models (Validation Performance) ===")
    print(comparison.to_string())
    comparison.to_csv(outputs_dir / "classification_all_models_comparison.csv")

    # Prefer strong ranking performance; use PR-AUC and F1 to break ties.
    best_model_name = comparison.index[0]
    print(f"\nSelected best model: {best_model_name}")

    # Retrieve the held-out test features and labels. These rows have not been
    # used to choose or fit the candidate model.
    cleaned_data_path = config["cleaned_data_path"]
    data = pd.read_csv(cleaned_data_path)
    _, _, test_features, _, _, test_labels = split_classification(data, config)

    # Load the exact preprocessing steps and candidate model saved during training.
    preprocessor = joblib.load(artifacts_dir / "preprocessor_classification.joblib")
    best_model = joblib.load(artifacts_dir / f"model_classification_{best_model_name}.joblib")

    # Apply training-time preprocessing, then make final test-set predictions.
    transformed_test_features = preprocessor.transform(test_features)
    predicted_labels = best_model.predict(transformed_test_features)
    positive_class_probabilities = (
        best_model.predict_proba(transformed_test_features)[:, 1]
        if hasattr(best_model, "predict_proba")
        else None
    )

    # Report the final test scores separately from validation scores.
    test_metrics = compute_classification_metrics(
        test_labels, predicted_labels, positive_class_probabilities
    )
    test_df = format_metrics_table({f"{best_model_name}_final_test": test_metrics})

    print("\n=== Final Test Set Evaluation ===")
    print(test_df.to_string())
    test_df.to_csv(outputs_dir / "classification_final_test_metrics.csv")

    # Save visual diagnostics to help inspect the model's test-set errors.
    plot_confusion_matrix(
        test_labels,
        predicted_labels,
        model_name=f"{best_model_name}_test",
        output_path=outputs_dir / f"cm_{best_model_name}_test.png",
    )
    if positive_class_probabilities is not None:
        plot_roc_pr_curves(
            test_labels,
            positive_class_probabilities,
            model_name=f"{best_model_name}_test",
            output_dir=outputs_dir,
        )

    # Mark the selected model as the default artifact used by live inference.
    joblib.dump(best_model, artifacts_dir / "model_classification_best.joblib")
    print(f"Saved canonical deployment artifact: {artifacts_dir / 'model_classification_best.joblib'}")

    return test_df