# Telecom Customer Churn Prevention & Retention Engine

An end-to-end, production-style Machine Learning project designed to **predict which telecom customers are likely to cancel their service (churn)**, explain **why** using SHAP, segment the customer base with **K-Means clustering**, recommend **explainable retention strategies**, monitor **data drift**, and support **controlled retraining**.

---

## Core Capabilities

1. **Leak-Free Preprocessing & Feature Engineering ([src/data_preprocessing.py](src/data_preprocessing.py)):**
   - Cleans the authentic IBM Telco dataset (`7,043 × 21`), fixes `11` blank `TotalCharges` rows (`tenure == 0`), engineers domain features (`is_new_customer`, `avg_monthly_spend`, `charge_diff`, `num_add_on_services`, `has_security_or_support`, `is_auto_pay`), and fits encoders/scalers strictly on the `80%` stratified training split.
2. **Multi-Model Training & Hyperparameter Tuning ([src/train_models.py](src/train_models.py), [src/tune_models.py](src/tune_models.py)):**
   - Compares `Dummy Baseline`, `Logistic Regression (Balanced & SMOTE)`, `Decision Tree`, `Random Forest`, `Gradient Boosting (SMOTE)`, `HistGradientBoosting`, `XGBoost`, and `LightGBM` using 5-fold stratified cross-validation (`Accuracy`, `Precision`, `Recall`, `F1_Score`, `ROC_AUC`, `PR_AUC`, Confusion Matrices). *(Note: `CatBoost` is coded cleanly and logged automatically if blocked by Windows Application Control on `_catboost.pyd`.)*
   - Optimizes top models with `GridSearchCV` and `RandomizedSearchCV` (`models/tuning_comparison.csv`, `models/best_params.json`).
3. **SHAP Explainability & Smart Retention Engine ([src/retention_engine.py](src/retention_engine.py)):**
   - Computes global feature importance (`Permutation ROC-AUC` & `Mean |SHAP|`), generates the global SHAP beeswarm summary plot (`models/shap_summary_plot.png`), explains **positive and negative** churn factors per customer, and applies explainable business rules (`Campaign`, `Contract Plan`, `Service Packages`, `Support Follow-Up`). *Recommendations support prioritized outreach and do not guarantee retention.*
4. **K-Means Customer Segmentation ([src/segmentation.py](src/segmentation.py)):**
   - Clusters customers on standardized behavioral/value features (`k = 5`, Silhouette = `0.4429`, 2D PCA = `98.0%` variance) into `High-Risk`, `New`, `Price-Sensitive`, `High-Value`, and `Loyal` customer segments.
5. **Model Monitoring & Controlled Retraining ([src/monitoring.py](src/monitoring.py), [src/retraining.py](src/retraining.py)):**
   - Tracks model versions (`models/registry/`), prediction distributions, statistical data drift (`PSI` + `KS` / `Chi-square`), and executes schema-validated champion-vs-challenger retraining with automatic fallback preservation and rollback.
6. **Integrated 5-Tab Streamlit Dashboard ([dashboard/app.py](dashboard/app.py)):**
   - **Tab 1 — Customer Predictor & Retention:** Single-customer presets/form + **Bulk CSV upload** with downloadable predictions and SHAP breakdowns.
   - **Tab 2 — Business Impact & Analytics:** Portfolio risk counts, estimated monthly/annual revenue at risk, and interactive retention simulator (distinct from actual measured dataset results).
   - **Tab 3 — Segmentation & SHAP:** 5 K-Means segments, 2D PCA cluster plot, Elbow/Silhouette plot, and global SHAP summary.
   - **Tab 4 — Model Performance & Tuning:** 9-model comparison + before/after optimization tables.
   - **Tab 5 — Monitoring & Retraining:** Live drift diagnostics, version registry comparison, CSV retraining gate, and fallback rollback.

---

## Dataset Source & Summary

- **Dataset:** IBM Telco Customer Churn (`Telco-Customer-Churn.csv`)
- **Official Source:** [IBM/telco-customer-churn-on-icp4d](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
- **Local Path:** `data/raw/Telco-Customer-Churn.csv` (kept out of Git via `.gitignore`)
- **Dimensions:** `7,043` customer rows × `21` columns (`0` duplicate rows)
- **Target Variable (`Churn`):** `No` = `5,174` (`73.46%`), `Yes` = `1,869` (`26.54%`)

---

## Folder Structure

```text
ML MODEL/
├── .venv/                  # Isolated Python 3.14.7 virtual environment (ignored by Git)
├── backups/                # Baseline snapshots prior to upgrades (ignored by Git)
├── data/
│   ├── raw/                # Original, untouched dataset (Telco-Customer-Churn.csv)
│   └── processed/          # Cleaned & prepared train/test datasets
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   └── 02_model_training_and_evaluation.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── train_models.py
│   ├── tune_models.py
│   ├── segmentation.py
│   ├── retention_engine.py
│   ├── monitoring.py
│   └── retraining.py
├── models/
│   ├── registry/           # Versioned model archives & fallback snapshots
│   ├── best_churn_model.joblib
│   ├── preprocessor.joblib
│   ├── segmentation_pipeline.joblib
│   ├── model_comparison.csv
│   ├── tuning_comparison.csv
│   ├── best_params.json
│   ├── model_metadata.json
│   ├── global_feature_importance.csv
│   ├── customer_segments_summary.csv
│   ├── reference_baseline.json
│   ├── monitoring_history.json
│   ├── shap_summary_plot.png
│   ├── kmeans_pca_clusters.png
│   └── kmeans_elbow_silhouette.png
├── dashboard/
│   └── app.py              # Integrated 5-tab Streamlit web dashboard
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

An isolated Python virtual environment (`.venv`) is recommended so dependencies do not conflict with other projects:

### Windows (PowerShell)
```powershell
# 1. Create virtual environment (if setting up fresh)
python -m venv .venv

# 2. Install dependencies (using python -m pip avoids pip.exe Application Control blocks)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

---

## Running Pipeline Scripts & Launching the Dashboard

Run all commands from the project root folder (`ML MODEL/`):

```powershell
# Optional: Re-run individual pipeline phases
.\.venv\Scripts\python.exe src/data_preprocessing.py
.\.venv\Scripts\python.exe src/train_models.py
.\.venv\Scripts\python.exe src/tune_models.py
.\.venv\Scripts\python.exe src/segmentation.py
.\.venv\Scripts\python.exe src/retention_engine.py
.\.venv\Scripts\python.exe src/monitoring.py

# Launch the interactive Streamlit dashboard in your browser
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

*(Note: On Windows, launching via `.\.venv\Scripts\python.exe -m streamlit` runs Streamlit safely through Python so it won't be blocked by Application Control on `.exe` stubs. Once started, open `http://localhost:8501` in your browser.)*
