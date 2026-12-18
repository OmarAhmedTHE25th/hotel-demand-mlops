# CSE382 End-to-End ML Project — City Hotel (H2)

## 1. Project Overview & Scope
This repository implements an end-to-end machine learning system for the City Hotel (`H2.csv`) booking demand dataset (António, Almeida, and Nunes, 2019). All preprocessing, modeling, tuning, dimensionality reduction, evaluation, and inference steps run through a modular Python CLI (`main.py`) backed by saved `.joblib` artifacts.

- **Data Preparation & EDA:** Verified `H2.csv` schema (`79,330 × 31`), automated `"NULL"` normalization, exact-duplicate removal, guest/night validation (`53,043` cleaned rows), and visual EDA (`outputs/`).
- **Task A (Regression — `ADR`):** Ridge, Random Forest, and XGBoost (plus Linear Regression reference) with 30-trial Optuna 5-fold CV tuning and single held-out test evaluation.
- **Task B (Classification — `IsCanceled`):** Logistic Regression, Random Forest, and XGBoost with Optuna 3-fold stratified CV tuning, validation selection by ROC-AUC, and single held-out test evaluation.
- **PCA & LDA Experiments:** Train-only PCA (`95%` cumulative variance: 32 PCs for classification, 31 PCs for regression) and LDA (`1` component for binary `IsCanceled`) compared against original features across supervised models.
- **Task C (Clustering):** Unsupervised segmentation with K-Means (full dataset), Agglomerative Hierarchical Clustering (5,000-row stratified sample + dendrogram), and Gaussian Mixture Model (full dataset), comparing baseline vs. unsupervised optimized configurations.
- **End-to-End Application & Inference:** Saved-artifact inference (`predict --task regression|classification|clustering`) without retraining, plus `summary` for inspecting all comparisons, best hyperparameters, test metrics, and artifact readiness.

## 2. Team Members & Roles
| Member Name                | Student ID | GitHub Account              | Assigned Task / Component                     |
|----------------------------|------------|-----------------------------|-----------------------------------------------|
| Omar Ahmed Abdel Hameed    | 24P0201    | OmarAhmedTHE25th            | Task B (Classification) & GUI                 |
| Mohamed Amr Nady           | 24P0477    | mohamedamrnady              | Task C (Clustering)   & PCA/LDA &  CLI Engine |
| Ahmed Mohamed Abd-Elmageed | 2400136    | ahmedmohamedioskareem-cloud | Task A (Regression) & EDA & Preprocessing     |


## 3. Repository & Submission
- **GitHub repository URL:** https://github.com/OmarAhmedTHE25th/hotel-demand-mlops
- **Latest implementation commit SHA:** `43830413f80224561bbc459b01a627f7b73712d9` *(update to final `HEAD` before zipping)*
- **Verification command:** `git rev-parse HEAD`
- **Artifacts policy:** Serialized `.joblib` pipelines in `artifacts/` are excluded from the repository ZIP via `.gitignore` and regenerated locally before the live discussion using the commands below.

## 4. Environment Setup & Data
### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data Placement
1. Download the City Hotel dataset: [H2.csv](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv)
2. Place it at: `data/H2.csv` *(do not merge `H1.csv`)*

## 5. Exact Reproduction & CLI Commands
### Data Verification, EDA & Cleaning
```powershell
python main.py analyze
python main.py eda
python main.py clean
python main.py features
```

### Task A — Regression (`ADR`)
```powershell
python main.py train --task regression --model all
python main.py tune --task regression --model all
python main.py evaluate --task regression --model all
```
*Outputs: `outputs/regression_results.csv`, `outputs/regression_test_results.csv`, diagnostic plots, and `artifacts/regression_best.joblib`.*

### Task B — Classification (`IsCanceled`)
```powershell
python main.py train --task classification
python main.py tune --task classification
python main.py evaluate --task classification
```
*Outputs: `outputs/classification/` and `artifacts/preprocessor_classification.joblib`, `artifacts/model_classification_best.joblib`.*

### PCA & LDA Dimensionality Reduction
```powershell
python main.py dim-reduction --task all
```
*Outputs: `outputs/dim_reduction/` and `artifacts/pca_classification.joblib`, `artifacts/lda_classification.joblib`, `artifacts/pca_regression.joblib`.*

### Task C — Clustering
```powershell
python main.py cluster --algorithm all --optimize
```
*Outputs: `outputs/clustering/` (comparison table, search log, dendrogram, PCA plots, cluster profiles) and `artifacts/clustering_best.joblib`.*

### Live Inference & Summary Reporting (No Retraining)
```powershell
python main.py predict --task regression --json sample_booking.json
python main.py predict --task classification --json sample_booking.json
python main.py predict --task clustering --json sample_booking.json
python main.py summary --task all
```
*(Omit `--json` to enter booking attributes interactively.)*

### Unit Tests
```powershell
pytest -q
```

## 6. Final Summary Results

### Task A (Regression — `ADR`)
Selected by lowest validation RMSE (`xgboost` tuned):

| Model         | Config               |  Val MAE |  Val RMSE |     Val R² | Test MAE | Test RMSE |    Test R² |
|---------------|----------------------|---------:|----------:|-----------:|---------:|----------:|-----------:|
| Ridge         | baseline             |    15.03 |     21.16 |     0.7177 |    14.69 |     20.75 |     0.7230 |
| Ridge         | tuned                |    15.03 |     21.16 |     0.7177 |    14.69 |     20.76 |     0.7230 |
| Random Forest | baseline             |     8.56 |     15.39 |     0.8506 |     8.26 |     14.54 |     0.8641 |
| Random Forest | tuned                |     8.49 |     14.91 |     0.8599 |     8.27 |     14.23 |     0.8698 |
| XGBoost       | baseline             |     9.55 |     15.22 |     0.8539 |     9.41 |     14.78 |     0.8596 |
| **XGBoost**   | **tuned (selected)** | **8.03** | **14.06** | **0.8754** | **7.81** | **13.36** | **0.8852** |

### Task B (Classification — `IsCanceled`)
Selected by highest validation ROC-AUC with PR-AUC and F1 tie-breakers (`xgboost_tuned`):

| Model                  | Split          |   Accuracy |  Precision |     Recall |         F1 |    ROC-AUC |     PR-AUC |
|------------------------|----------------|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|
| Logistic Regression    | val (baseline) |     0.7824 |     0.6741 |     0.5414 |     0.6005 |     0.8415 |     0.6785 |
| Logistic Regression    | val (tuned)    |     0.7815 |     0.6724 |     0.5397 |     0.5988 |     0.8415 |     0.6789 |
| Random Forest          | val (baseline) |     0.8159 |     0.7288 |     0.6217 |     0.6710 |     0.8854 |     0.7708 |
| Random Forest          | val (tuned)    |     0.8203 |     0.7488 |     0.6092 |     0.6719 |     0.8910 |     0.7843 |
| XGBoost                | val (baseline) |     0.8213 |     0.7285 |     0.6509 |     0.6875 |     0.8892 |     0.7751 |
| XGBoost                | val (tuned)    |     0.8198 |     0.7209 |     0.6579 |     0.6880 |     0.8934 |     0.7860 |
| **XGBoost (selected)** | **final test** | **0.8230** | **0.7316** | **0.6543** | **0.6908** | **0.8892** | **0.7877** |

### PCA & LDA Comparison (Validation)
- **Classification (`88` original → `32` PCA PCs at 95.2% variance → `1` LDA component):**
  - Logistic Regression ROC-AUC: Original `0.8415` | PCA `0.8331` | LDA `0.8379` (PR-AUC `0.6805` > `0.6786`)
  - Random Forest ROC-AUC: Original `0.8854` | PCA `0.8740` | LDA `0.7608`
  - XGBoost ROC-AUC: Original `0.8915` | PCA `0.8793` | LDA `0.8360`
- **Regression (`85` original → `31` PCA PCs at 95.2% variance):**
  - Ridge RMSE / R²: Original `21.16` / `0.7177` | PCA `26.69` / `0.5508`
  - XGBoost RMSE / R²: Original `15.22` / `0.8539` | PCA `18.46` / `0.7851`

### Task C (Clustering — Unsupervised Segmentation)
| Algorithm            | Config        | Best Parameters          |     k | Silhouette | Davies-Bouldin | Calinski-Harabasz |  Fit (s) |
|----------------------|---------------|--------------------------|------:|-----------:|---------------:|------------------:|---------:|
| K-Means (full)       | baseline      | `k-means++`, `n_init=10` |     5 |     0.2157 |         1.3600 |           8765.79 |     0.99 |
| **K-Means (full)**   | **optimized** | `k-means++`, `n_init=20` | **6** | **0.2251** |     **1.2057** |       **9151.38** | **1.30** |
| Agglomerative (n=5k) | baseline      | `linkage="ward"`         |     5 |     0.2139 |         1.3630 |            859.02 |     0.98 |
| Agglomerative (n=5k) | optimized     | `linkage="average"`      |     3 |     0.6248 |         0.4915 |            228.94 |     1.01 |
| GMM (full)           | baseline      | `covariance_type="full"` |     5 |     0.0416 |         2.9318 |           1920.91 |     7.10 |
| **GMM (full)**       | **optimized** | `covariance_type="tied"` | **4** | **0.2526** |     **1.2422** |       **5908.11** | **3.96** |

*Note:* Agglomerative `average` linkage (`k=3`) inflates Silhouette by isolating 34 outlier bookings (`0.68%`) from the remaining `99.32%` (causing Calinski-Harabasz to drop to `228.94`). K-Means (`k=6`) and GMM (`k=4`, `tied`) produce balanced, interpretable booking segments.

## 7. Individual Contributions (Verified from Git Commit History)
- **Ahmed Mohamed Abd-Elmageed (`ahmedmohamedioskareem-cloud`):** Dataset loader, cleaning rules, EDA (`src/data/`), split manifests, and shared preprocessing pipeline (`src/preprocessing/`, commit `1a93fa2`); Task A regression models, Optuna tuning, evaluation, held-out test scoring, and initial ADR prediction (`src/regression/`, `src/tuning/optuna_search.py`, `src/evaluation/`, commit `0d7b3be`).
- **Omar Ahmed Abdel Hameed (`OmarAhmedTHE25th`):** Task B classification models (Logistic Regression, Random Forest, XGBoost), Optuna tuning, 6-model validation comparison, ROC/PR/confusion-matrix diagnostics, tie-breaker selection, held-out test evaluation, unit tests (`tests/test_classification.py`), and Tkinter GUI (`gui.py`, commits `74b2026`, `64e36eb`, `2ea2a5b`, `269a080`).
- **Mohamed Amr Nady (`mohamedamrnady`):** Task C clustering (K-Means, Agglomerative + dendrogram, GMM, unsupervised tuning, and segment profiles in `src/clustering/`, commits `f17b214`, `4383041`), PCA/LDA dimensionality reduction (`src/features/dim_reduction.py`, commits `aec41ec`, `e7e9f9e`), and saved-artifact inference plus unified CLI summary (`src/inference/`, `main.py`, commit `736f00e`).