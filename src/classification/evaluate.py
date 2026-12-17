"""Evaluation utilities for binary classification (IsCanceled)."""

from pathlib import Path
from typing import Optional, Union

import matplotlib
from sklearn.metrics import precision_recall_curve, roc_curve
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    true_labels: Union[pd.Series, np.ndarray],
    predicted_labels: Union[pd.Series, np.ndarray],
    positive_class_probabilities: Optional[Union[pd.Series, np.ndarray]] = None,
) -> dict[str, float]:
    """Calculate classification scores from known labels and model predictions.

    Probability-based scores are included only when the caller provides class
    probabilities; otherwise they are marked as unavailable with NaN.
    """
    # These four metrics compare the predicted class (canceled or not) with truth.
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(precision_score(true_labels, predicted_labels, zero_division=0)),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
    }

    if positive_class_probabilities is not None:
        # ROC-AUC and PR-AUC assess how well probability scores rank the classes,
        # rather than relying only on the model's final yes/no decisions.
        metrics["roc_auc"] = float(
            roc_auc_score(true_labels, positive_class_probabilities)
        )
        metrics["pr_auc"] = float(
            average_precision_score(true_labels, positive_class_probabilities)
        )
    else:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan

    return metrics


def plot_confusion_matrix(
    true_labels: Union[pd.Series, np.ndarray],
    predicted_labels: Union[pd.Series, np.ndarray],
    model_name: str,
    output_path: Optional[Union[str, Path]] = None,
    normalize: Optional[str] = None,
) -> np.ndarray:
    """Plot counts of correct/incorrect predictions and optionally save the image."""
    # Rows show actual classes; columns show the classes predicted by the model.
    cm = confusion_matrix(true_labels, predicted_labels, normalize=normalize)
    # These names make the matrix readable for the IsCanceled target (0 or 1).
    class_labels = ["Not Canceled (0)", "Canceled (1)"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_labels,
        yticklabels=class_labels,
        title=f"Confusion Matrix: {model_name}",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    # Normalized matrices contain fractions; raw-count matrices contain integers.
    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], fmt),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    plt.close(fig)
    return cm


def plot_roc_pr_curves(
    true_labels: Union[pd.Series, np.ndarray],
    positive_class_probabilities: Union[pd.Series, np.ndarray],
    model_name: str,
    output_dir: Union[str, Path] = "outputs",
) -> None:
    """Save ROC and precision-recall plots using positive-class probabilities."""
    # Create the output folder if it does not exist yet.
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ROC shows the trade-off between true-positive and false-positive rates.
    fpr, tpr, _ = roc_curve(true_labels, positive_class_probabilities)
    auc_val = roc_auc_score(true_labels, positive_class_probabilities)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc_val:.4f})", color="darkorange", lw=2)
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.05],
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"ROC Curve: {model_name}",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path / f"roc_{model_name}.png")
    plt.close(fig)

    # The precision-recall curve is especially useful when class counts differ.
    precision, recall, _ = precision_recall_curve(
        true_labels, positive_class_probabilities
    )
    pr_auc_val = average_precision_score(true_labels, positive_class_probabilities)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"PR (AP = {pr_auc_val:.4f})", color="green", lw=2)
    ax.set(
        xlim=[0.0, 1.0],
        ylim=[0.0, 1.05],
        xlabel="Recall",
        ylabel="Precision",
        title=f"Precision-Recall Curve: {model_name}",
    )
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path / f"pr_{model_name}.png")
    plt.close(fig)

def format_metrics_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Turn per-model scores into a consistently ordered comparison table."""
    # Each dictionary entry becomes a row; common scores appear first when present.
    df = pd.DataFrame.from_dict(results, orient="index")
    columns_order = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "cv_f1",
        "fit_seconds",
    ]
    available_cols = [c for c in columns_order if c in df.columns]
    extra_cols = [c for c in df.columns if c not in available_cols]
    return df[available_cols + extra_cols].round(4)