"""Model definitions and factories for Task B classification."""

from typing import Any, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def get_baseline_models(random_seed: int = 42) -> Dict[str, Any]:
    """Return dictionary of untuned baseline classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
            solver="lbfgs",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_seed,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,
            random_state=random_seed,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }

