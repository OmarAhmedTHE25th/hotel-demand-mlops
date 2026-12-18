"""Hyperparameter tuning for classification models using Optuna."""

import json
import optuna
import pandas as pd
import joblib
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score

from src.classification.evaluate import (
    compute_classification_metrics,
    format_metrics_table,
    plot_confusion_matrix,
    plot_roc_pr_curves,
)
from src.classification.models import get_baseline_models
from src.data.loader import load_config
from src.preprocessing.pipeline import build_preprocessor
from src.preprocessing.splits import split_classification

def objective(trial, model_name, training_features, training_labels, random_seed):
    """Build one suggested model and score it on folds of the training split."""
    # Optuna supplies candidate parameter values; the branch selects which
    # classifier and parameter ranges are appropriate for the current model.
    if model_name == "logistic_regression":
        c = trial.suggest_float("C", 1e-3, 10.0, log=True)
        solver = trial.suggest_categorical("solver", ["lbfgs", "saga"])
        model = LogisticRegression(C=c, solver=solver, max_iter=1000, random_state=random_seed)
    
    elif model_name == "random_forest":
        n_estimators = trial.suggest_int("n_estimators", 100, 500)
        max_depth = trial.suggest_int("max_depth", 5, 30)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        model = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            min_samples_split=min_samples_split,
            random_state=random_seed,
            n_jobs=-1
        )
        
    elif model_name == "xgboost":
        n_estimators = trial.suggest_int("n_estimators", 100, 500)
        max_depth = trial.suggest_int("max_depth", 3, 10)
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        subsample = trial.suggest_float("subsample", 0.5, 1.0)
        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_seed,
            eval_metric="logloss",
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Average F1 across three folds. F1 balances precision and recall and is the
    # score Optuna will try to maximize for each candidate configuration.
    score = cross_val_score(
        model, training_features, training_labels, n_jobs=-1, cv=3, scoring="f1"
    ).mean()
    return score

def tune_classification(
    task: str = "classification",
    config: Optional[Dict[str, Any]] = None,
    n_trials: Optional[int] = None,
) -> pd.DataFrame:
    """Search for better classifier settings and report validation performance."""
    # Prevent accidentally running this classification-only workflow for another task.
    if task != "classification":
        raise ValueError(f"Tuning called for task: {task}")

    # Load shared configuration and the cleaned dataset used by the project.
    if config is None:
        config = load_config()

    random_seed = int(config.get("random_seed", 42))
    cleaned_data_path = config["cleaned_data_path"]
    data = pd.read_csv(cleaned_data_path)

    # Tune and compare using train/validation data only; reserve test data for the
    # final evaluation step after the best model has been selected.
    (
        training_features,
        validation_features,
        _,
        training_labels,
        validation_labels,
        _,
    ) = split_classification(data, config)

    # Fit preprocessing on the training data and reuse it for validation data.
    preprocessor = build_preprocessor("classification", config)
    transformed_training_features = preprocessor.fit_transform(training_features)
    transformed_validation_features = preprocessor.transform(validation_features)

    models = get_baseline_models(random_seed=random_seed)
    results = {}
    best_params_summary: Dict[str, Any] = {}

    artifacts_dir = Path(config.get("artifacts_dir", "artifacts"))
    outputs_dir = Path(config.get("outputs_dir", "outputs")) / "classification"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Tune each classifier independently so each gets its own best parameter set.
    for name in models.keys():
        print(f"Tuning model: {name}...")
        # Use a small default search budget, or the explicitly requested number.
        if n_trials is not None:
            n_trials_to_run = n_trials
        else:
            n_trials_to_run = 5 if name in ["random_forest", "xgboost"] else 10
        # A seeded sampler makes the search repeatable between runs.
        sampler = optuna.samplers.TPESampler(seed=random_seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        # Each trial calls objective() to train on folds and return its average F1.
        study.optimize(
            lambda trial: objective(
                trial,
                name,
                transformed_training_features,
                training_labels,
                random_seed,
            ),
            n_trials=n_trials_to_run,
        )

        print(f"Best params for {name}: {study.best_params}")
        best_params_summary[name] = {
            "best_cv_f1": round(float(study.best_value), 4),
            "n_trials": n_trials_to_run,
            "best_params": study.best_params,
        }

        # Recreate the selected model using its best settings, then fit it on the
        # complete training split before checking it against validation rows.
        if name == "logistic_regression":
            best_model = LogisticRegression(**study.best_params, max_iter=1000, random_state=random_seed)
        elif name == "random_forest":
            best_model = RandomForestClassifier(**study.best_params, random_state=random_seed, n_jobs=-1)
        elif name == "xgboost":
            best_model = XGBClassifier(**study.best_params, random_state=random_seed, eval_metric="logloss", n_jobs=-1)
        else:
            raise ValueError(f"Unsupported classification model: {name}")

        started = perf_counter()
        best_model.fit(transformed_training_features, training_labels)
        fit_seconds = perf_counter() - started

        # Generate class decisions and, where available, probabilities for class 1.
        predicted_labels = best_model.predict(transformed_validation_features)
        positive_class_probabilities = None
        if hasattr(best_model, "predict_proba"):
            positive_class_probabilities = best_model.predict_proba(
                transformed_validation_features
            )[:, 1]

        # Keep validation metrics so this model can be compared with baselines.
        metrics = compute_classification_metrics(
            validation_labels, predicted_labels, positive_class_probabilities
        )
        metrics["cv_f1"] = float(study.best_value)
        metrics["fit_seconds"] = fit_seconds
        results[f"{name}_tuned"] = metrics

        plot_confusion_matrix(
            validation_labels,
            predicted_labels,
            model_name=f"{name}_tuned",
            output_path=outputs_dir / f"cm_{name}_tuned.png",
        )
        if positive_class_probabilities is not None:
            plot_roc_pr_curves(
                validation_labels,
                positive_class_probabilities,
                model_name=f"{name}_tuned",
                output_dir=outputs_dir,
            )

        # Store this tuned model for the later model-selection/test step.
        joblib.dump(best_model, artifacts_dir / f"model_classification_{name}_tuned.joblib")

    # Save a readable score table and the best settings found for each classifier.
    report_df = format_metrics_table(results)
    print("\n--- Tuned Validation Performance ---")
    print(report_df.to_string())

    report_df.to_csv(outputs_dir / "classification_tuned_metrics.csv")
    (outputs_dir / "classification_best_params.json").write_text(
        json.dumps(best_params_summary, indent=2) + "\n", encoding="utf-8"
    )
    return report_df
