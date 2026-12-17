"""Model definitions and factories for Task B classification."""

from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_baseline_models(random_seed: int = 42) -> Dict[str, Any]:
    """Create the three starting classifiers used before hyperparameter tuning."""
    return {
        # Logistic regression is a simple linear model and provides a useful baseline.
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
            solver="lbfgs",
        ),
        # A random forest combines many decision trees to model non-linear patterns.
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_seed,
            n_jobs=-1,
        ),
        # XGBoost builds trees in sequence, with each tree correcting earlier errors.
        "xgboost": XGBClassifier(
            n_estimators=100,
            random_state=random_seed,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }
