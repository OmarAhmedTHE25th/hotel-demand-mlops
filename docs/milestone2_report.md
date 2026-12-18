# CSE382 Milestone 2: Final Project Report

> **Note:** This report documents the completed Milestone 2 experiments. Task B (Classification) sections are complete below; Task A (Regression), Task C (Clustering), PCA/LDA, and End-to-End Application sections can be merged into this document by their respective owners.

---

## Task B — Classification (`IsCanceled`)

### B.1 Experimental Protocol, Feature Representation, and Leakage Controls

- **Target:** Binary `IsCanceled` (`1` = canceled, `0` = not canceled).
- **Prediction Point:** Booking creation time (when the reservation enters the PMS).
- **Dataset & Splits:** Cleaned City Hotel (`H2_clean.csv`, 53,043 rows, 31 source columns) partitioned via a fixed-seed (`random_seed: 42`) stratified 70 / 15 / 15 split stored in `data/splits/classification_indices.json`:
  - **Train:** 37,130 rows (`IsCanceled=0`: 69.80%, `IsCanceled=1`: 30.20%)
  - **Validation:** 7,956 rows (`IsCanceled=0`: 69.80%, `IsCanceled=1`: 30.20%)
  - **Test:** 7,957 rows (`IsCanceled=0`: 69.79%, `IsCanceled=1`: 30.21%)
- **Feature Representation:** 24 booking-time source predictors transformed by `build_preprocessor("classification", config)` (fitted strictly on `X_train` and saved to `artifacts/preprocessor_classification.joblib`) into **88 numeric/one-hot features**:
  - Stateless engineered features: `total_nights`, `total_guests`, `HasAgent`, `HasCompany` (raw `Company` dropped).
  - `log1p(LeadTime)` transform (`log_transform_leadtime: true`), median imputation, and `StandardScaler` for numeric columns.
  - Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for low-cardinality categoricals; `"Unknown"` imputation + `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01)` for high-cardinality categoricals (`Country`, `Agent`).
- **Leakage Prevention:**
  - Direct outcome fields (`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`) and post-booking lifecycle fields (`AssignedRoomType`, `BookingChanges`, `DaysInWaitingList`) are excluded from the feature set.
  - `ADR` is excluded by default (`classification_use_adr: false`) to prevent indirect target leakage from pricing adjustments.
  - Hyperparameter search uses 3-fold stratified cross-validation exclusively on `X_train`. Model comparison and selection use `X_val` only. The held-out `X_test` split is evaluated once, after model selection is frozen.

---

### B.2 Candidate Model Families and Baseline Configurations

Three distinct model families (including two ensemble/boosting families, satisfying Sections 8 and 11) were evaluated under identical preprocessing (`88` features) and random seed (`42`):

| Model Family            | Baseline Implementation (`src/classification/models.py`) | Key Baseline Hyperparameters                                                                                                                         |
|-------------------------|----------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Logistic Regression** | `sklearn.linear_model.LogisticRegression`                | `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `random_state=42`                                                                                        |
| **Random Forest**       | `sklearn.ensemble.RandomForestClassifier`                | `n_estimators=100`, `max_depth=None`, `min_samples_split=2`, `random_state=42`, `n_jobs=-1`                                                          |
| **XGBoost**             | `xgboost.XGBClassifier`                                  | `n_estimators=100`, `max_depth=6` (default), `learning_rate=0.3` (default), `subsample=1.0`, `eval_metric="logloss"`, `random_state=42`, `n_jobs=-1` |

---

### B.3 Hyperparameter Optimization (Optuna)

Hyperparameter tuning is implemented in [`src/tuning/classification.py`](../src/tuning/classification.py) using Optuna's Tree-structured Parzen Estimator (`optuna.samplers.TPESampler(seed=42)`) maximizing 3-fold stratified cross-validation F1 (`scoring="f1"`) on the transformed training split (`X_train_trans`, 37,130 rows).

#### Search Spaces

| Model                   | Hyperparameter      | Search Range / Space | Scale / Type      | Optuna Trials |
|-------------------------|---------------------|----------------------|-------------------|--------------:|
| **Logistic Regression** | `C`                 | `[1e-3, 10.0]`       | Log-uniform float |            10 |
|                         | `solver`            | `{"lbfgs", "saga"}`  | Categorical       |               |
| **Random Forest**       | `n_estimators`      | `[100, 500]`         | Uniform integer   |             5 |
|                         | `max_depth`         | `[5, 30]`            | Uniform integer   |               |
|                         | `min_samples_split` | `[2, 20]`            | Uniform integer   |               |
| **XGBoost**             | `n_estimators`      | `[100, 500]`         | Uniform integer   |             5 |
|                         | `max_depth`         | `[3, 10]`            | Uniform integer   |               |
|                         | `learning_rate`     | `[0.01, 0.3]`        | Log-uniform float |               |
|                         | `subsample`         | `[0.5, 1.0]`         | Uniform float     |               |

#### Rationale: Why `f1` for Tuning and `roc_auc` for Final Selection

- **Why `f1` was chosen as the Optuna tuning objective (`cv_f1`):** The cleaned City Hotel dataset is moderately imbalanced (~30.2% canceled vs. ~69.8% not canceled). Optimizing raw accuracy during hyperparameter search biases classifiers toward conservative majority-class predictions that suppress cancellation recall. Maximizing 3-fold CV `f1` directly optimizes the harmonic mean of precision and recall on the positive class (`IsCanceled = 1`) at the default 0.50 operating threshold, ensuring that tuned models balance false cancellation alarms against missed cancellations.
- **Why `roc_auc` (with `pr_auc` and `f1` tie-breakers) was chosen as the final model-selection criterion:** After each model family is tuned, the final deployment winner is chosen on the untouched validation split by sorting on `["roc_auc", "pr_auc", "f1"]` (descending) in [`src/classification/select_and_test.py`](../src/classification/select_and_test.py). Unlike fixed-threshold metrics, **ROC-AUC** evaluates overall ranking quality across every possible probability threshold. In hotel revenue management, the operational threshold for overbooking or deposit intervention varies with seasonal occupancy and cancellation costs, so selecting the classifier with the strongest threshold-independent discrimination preserves flexibility downstream. Adding `pr_auc` (minority-class ranking quality) and `f1` as deterministic secondary sort keys prevents arbitrary selection when rounded 4-decimal ROC-AUC values tie (as seen below between `logistic_regression_tuned` and `logistic_regression_baseline`, both at `roc_auc = 0.8415`, where `pr_auc` breaks the tie `0.6789` vs. `0.6785`).

#### Best Configurations Found

Stored in [`outputs/classification/classification_best_params.json`](../outputs/classification/classification_best_params.json):

| Model                   | Best 3-Fold CV F1 | Best Hyperparameters                                                           |
|-------------------------|------------------:|--------------------------------------------------------------------------------|
| **Logistic Regression** |          `0.5893` | `C=2.1368`, `solver="lbfgs"` (`max_iter=1000`)                                 |
| **Random Forest**       |          `0.6682` | `n_estimators=250`, `max_depth=29`, `min_samples_split=15`                     |
| **XGBoost**             |          `0.6767` | `n_estimators=250`, `max_depth=10`, `learning_rate=0.1206`, `subsample=0.7993` |

---

### B.4 Baseline vs. Tuned Validation Comparison

All six models (three baselines + three tuned models) were evaluated on the exact same 7,956-row validation split. Results are exported to [`outputs/classification/classification_all_models_comparison.csv`](../outputs/classification/classification_all_models_comparison.csv) and ranked by `["roc_auc", "pr_auc", "f1"]`:

|  Rank | Model                          |   Accuracy |  Precision |     Recall |         F1 |    ROC-AUC |     PR-AUC | 3-Fold CV F1 | Fit Time (s) |
|------:|--------------------------------|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-------------:|-------------:|
| **1** | **`xgboost_tuned`**            | **0.8198** | **0.7209** | **0.6579** | **0.6880** | **0.8934** | **0.7860** |   **0.6767** |   **8.3141** |
|     2 | `random_forest_tuned`          |     0.8203 |     0.7488 |     0.6092 |     0.6719 |     0.8910 |     0.7843 |       0.6682 |       8.6765 |
|     3 | `xgboost_baseline`             |     0.8213 |     0.7285 |     0.6509 |     0.6875 |     0.8892 |     0.7751 |       0.6778 |       0.8207 |
|     4 | `random_forest_baseline`       |     0.8159 |     0.7288 |     0.6217 |     0.6710 |     0.8854 |     0.7708 |       0.6716 |       3.3884 |
|     5 | `logistic_regression_tuned`    |     0.7815 |     0.6724 |     0.5397 |     0.5988 |     0.8415 |     0.6789 |       0.5893 |       1.8056 |
|     6 | `logistic_regression_baseline` |     0.7824 |     0.6741 |     0.5414 |     0.6005 |     0.8415 |     0.6785 |       0.5886 |       1.9566 |

#### Key Observations

1. **Non-linear tree ensembles substantially outperform linear models:** Both Random Forest and XGBoost exceed Logistic Regression by ~0.04–0.05 in ROC-AUC (~0.89 vs. 0.84), ~0.10 in PR-AUC (~0.78 vs. 0.68), and ~0.07–0.09 in F1 (~0.67–0.69 vs. 0.60), confirming strong non-linear feature interactions in cancellation behavior (e.g., `LeadTime` interacting with `DepositType`, `MarketSegment`, and `Country`).
2. **Baseline vs. Tuned Gains:**
   - **XGBoost:** Tuning improved validation ROC-AUC from `0.8892` to `0.8934` (+0.0042), PR-AUC from `0.7751` to `0.7860` (+0.0109), recall from `0.6509` to `0.6579` (+0.0070), and F1 from `0.6875` to `0.6880` (+0.0005), at a fit-time increase from `0.82 s` to `8.31 s` due to deeper trees (`max_depth=10`) and 250 boosting rounds.
   - **Random Forest:** Tuning improved validation accuracy (`0.8159` → `0.8203`), precision (`0.7288` → `0.7488`, +0.0200), ROC-AUC (`0.8854` → `0.8910`, +0.0056), and PR-AUC (`0.7708` → `0.7843`, +0.0135) by regularizing tree splits (`min_samples_split=15`, `max_depth=29`) and increasing `n_estimators` to 250 (`fit_seconds`: `3.39 s` → `8.68 s`).
   - **Logistic Regression:** Performance is virtually flat across `C` values (`roc_auc = 0.8415` for both baseline and tuned, `pr_auc` +0.0004), indicating that the linear model is limited by functional form (high bias) rather than regularization strength.
3. **Validation Diagnostic Figures:**
   - Baseline confusion matrices: [`cm_logistic_regression_baseline.png`](../outputs/classification/cm_logistic_regression_baseline.png), [`cm_random_forest_baseline.png`](../outputs/classification/cm_random_forest_baseline.png), [`cm_xgboost_baseline.png`](../outputs/classification/cm_xgboost_baseline.png).
   - Tuned confusion matrices: [`cm_logistic_regression_tuned.png`](../outputs/classification/cm_logistic_regression_tuned.png), [`cm_random_forest_tuned.png`](../outputs/classification/cm_random_forest_tuned.png), [`cm_xgboost_tuned.png`](../outputs/classification/cm_xgboost_tuned.png).
   - Tuned ROC & PR curves: [`roc_logistic_regression_tuned.png`](../outputs/classification/roc_logistic_regression_tuned.png), [`pr_logistic_regression_tuned.png`](../outputs/classification/pr_logistic_regression_tuned.png), [`roc_random_forest_tuned.png`](../outputs/classification/roc_random_forest_tuned.png), [`pr_random_forest_tuned.png`](../outputs/classification/pr_random_forest_tuned.png), [`roc_xgboost_tuned.png`](../outputs/classification/roc_xgboost_tuned.png), [`pr_xgboost_tuned.png`](../outputs/classification/pr_xgboost_tuned.png).

---

### B.5 Final Model Selection and Held-Out Test-Set Results

Based on the highest validation **ROC-AUC (`0.8934`)**, **PR-AUC (`0.7860`)**, and **F1 (`0.6880`)**, **`xgboost_tuned`** was selected as the final Task B model and saved as the canonical deployment artifact `artifacts/model_classification_best.joblib`.

A single blind evaluation was then executed on the held-out 7,957-row test split (`outputs/classification/classification_final_test_metrics.csv`):

| Split                        | Model               |   Accuracy |  Precision |     Recall |         F1 |    ROC-AUC |     PR-AUC |
|------------------------------|---------------------|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|
| Validation (`n = 7,956`)     | `xgboost_tuned`     |     0.8198 |     0.7209 |     0.6579 |     0.6880 |     0.8934 |     0.7860 |
| **Final Test (`n = 7,957`)** | **`xgboost_tuned`** | **0.8230** | **0.7316** | **0.6543** | **0.6908** | **0.8892** | **0.7877** |

#### Test-Set Interpretation

- **Strong Generalization:** Test metrics closely mirror validation metrics across every measure—accuracy (`0.8230` vs. `0.8198`), precision (`0.7316` vs. `0.7209`), F1 (`0.6908` vs. `0.6880`), and PR-AUC (`0.7877` vs. `0.7860`) are slightly higher on the test set, while ROC-AUC differs by only `-0.0042` (`0.8892` vs. `0.8934`). This confirms that tuning did not overfit the validation split and that the pipeline generalizes reliably to unseen bookings.
- **Test Diagnostic Figures:**
  - Confusion matrix: [`cm_xgboost_tuned_test.png`](../outputs/classification/cm_xgboost_tuned_test.png)
  - ROC curve: [`roc_xgboost_tuned_test.png`](../outputs/classification/roc_xgboost_tuned_test.png)
  - Precision-Recall curve: [`pr_xgboost_tuned_test.png`](../outputs/classification/pr_xgboost_tuned_test.png)

---

### B.6 Reproducibility and Verification Commands

```bash
python main.py train --task classification
python main.py tune --task classification
python main.py evaluate --task classification
pytest tests/test_classification.py -v
```
