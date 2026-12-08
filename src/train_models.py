"""Model training, cross-validation, and comparison for Upgrade Phase 1.

Loads the cleaned dataset ``data/processed/telco_churn_cleaned.csv``, creates a
stratified 80/20 train/test split using ``src.data_preprocessing`` (fitting the
preprocessing pipeline strictly on training data to prevent leakage), trains and
evaluates multiple classification algorithms with 5-fold stratified CV:
  - Dummy Baseline (Majority)
  - Logistic Regression (Balanced & SMOTE)
  - Decision Tree (Balanced)
  - Random Forest (Balanced)
  - Gradient Boosting (SMOTE)
  - HistGradientBoosting (Balanced)
  - XGBoost (Weighted)
  - LightGBM (Balanced)
  - CatBoost (Weighted, when allowed by OS Application Control)

Saves the best model, fitted preprocessor, comparison table, and metadata to ``models/``.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import prepare_train_test_splits

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_lightgbm_dll_path() -> None:
    """Register scikit-learn's bundled OpenMP directory so LightGBM finds vcomp140.dll on Windows."""
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        sklearn_libs = Path(sklearn.__file__).resolve().parent / ".libs"
        if sklearn_libs.exists():
            os.add_dll_directory(str(sklearn_libs))


def _import_lightgbm() -> Tuple[Optional[Any], Optional[str]]:
    """Import LGBMClassifier cleanly after registering OpenMP DLL path."""
    try:
        ensure_lightgbm_dll_path()
        from lightgbm import LGBMClassifier

        return LGBMClassifier, None
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, f"{type(exc).__name__}: {exc}"


def _import_catboost() -> Tuple[Optional[Any], Optional[str]]:
    """Attempt to import CatBoostClassifier and report OS/DLL blocks transparently."""
    try:
        from catboost import CatBoostClassifier

        return CatBoostClassifier, None
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, f"{type(exc).__name__}: {exc}"


def build_candidate_models(
    scale_pos_weight: float,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Return candidate classifiers and a map of any skipped/unavailable algorithms."""
    unavailable: Dict[str, str] = {}

    models: Dict[str, Any] = {
        "Dummy Baseline (Majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced",
            C=1.0,
            max_iter=1000,
            random_state=42,
        ),
        "Logistic Regression (SMOTE)": ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ]
        ),
        "Decision Tree (Balanced)": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting (SMOTE)": ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=150,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (Balanced)": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=3.0,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost (Weighted)": XGBClassifier(
            n_estimators=160,
            max_depth=3,
            learning_rate=0.04,
            min_child_weight=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    lgbm_cls, lgbm_err = _import_lightgbm()
    if lgbm_cls is not None:
        models["LightGBM (Balanced)"] = lgbm_cls(
            n_estimators=160,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.04,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    elif lgbm_err:
        unavailable["LightGBM (Balanced)"] = lgbm_err

    catboost_cls, cb_err = _import_catboost()
    if catboost_cls is not None:
        models["CatBoost (Weighted)"] = catboost_cls(
            iterations=250,
            depth=4,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            scale_pos_weight=scale_pos_weight,
            random_seed=42,
            verbose=0,
        )
    elif cb_err:
        unavailable["CatBoost (Weighted)"] = cb_err

    return models, unavailable


def _compute_metrics(
    y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Compute classification metrics for binary churn prediction."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Dict[str, int]], Dict[str, str]]:
    """Run 5-fold stratified CV and test-set evaluation for all available models."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    models, unavailable = build_candidate_models(scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    rows: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    conf_matrices: Dict[str, Dict[str, int]] = {}

    for name, model in models.items():
        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_s = time.perf_counter() - t0

        train_pred = model.predict(X_train)
        train_prob = model.predict_proba(X_train)[:, 1]
        train_metrics = _compute_metrics(y_train, train_pred, train_prob)

        t1 = time.perf_counter()
        test_pred = model.predict(X_test)
        test_prob = model.predict_proba(X_test)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0
        test_metrics = _compute_metrics(y_test, test_pred, test_prob)

        tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
        conf_matrices[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        fitted_models[name] = model

        rows.append(
            {
                "Model": name,
                "CV_Recall": round(float(cv_res["test_recall"].mean()), 4),
                "CV_F1": round(float(cv_res["test_f1"].mean()), 4),
                "CV_ROC_AUC": round(float(cv_res["test_roc_auc"].mean()), 4),
                "Accuracy": round(test_metrics["accuracy"], 4),
                "Precision": round(test_metrics["precision"], 4),
                "Recall": round(test_metrics["recall"], 4),
                "F1_Score": round(test_metrics["f1"], 4),
                "ROC_AUC": round(test_metrics["roc_auc"], 4),
                "PR_AUC": round(test_metrics["pr_auc"], 4),
                "Train_ROC_AUC": round(train_metrics["roc_auc"], 4),
                "Overfit_Gap_AUC": round(
                    train_metrics["roc_auc"] - test_metrics["roc_auc"], 4
                ),
                "Train_Time_s": round(train_time_s, 3),
                "Infer_Time_ms": round(infer_ms, 2),
            }
        )

    results_df = pd.DataFrame(rows)
    return results_df, fitted_models, conf_matrices, unavailable


def select_best_model(results_df: pd.DataFrame) -> str:
    """Select the best non-dummy model balancing CV ROC-AUC and F1/Recall for churn."""
    candidates = results_df[results_df["Model"] != "Dummy Baseline (Majority)"].copy()
    candidates["Selection_Score"] = 0.5 * candidates["CV_ROC_AUC"] + 0.5 * candidates["CV_F1"]
    best_row = candidates.sort_values(
        by=["Selection_Score", "CV_Recall"], ascending=False
    ).iloc[0]
    return str(best_row["Model"])


def run_training_pipeline() -> None:
    """Execute Upgrade Phase 1 model training, comparison, and artifact saving."""
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_DATA_PATH}")

    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_splits(cleaned_df)

    print(f"Loaded cleaned dataset: {cleaned_df.shape}")
    print(f"Train split: {X_train.shape} (Churn={y_train.mean()*100:.2f}%)")
    print(f"Test split:  {X_test.shape} (Churn={y_test.mean()*100:.2f}%)\n")

    results_df, fitted_models, conf_matrices, unavailable = evaluate_models(
        X_train, X_test, y_train, y_test
    )
    best_name = select_best_model(results_df)
    best_model = fitted_models[best_name]

    if unavailable:
        print("=== UNAVAILABLE / BLOCKED ALGORITHMS ===")
        for alg_name, reason in unavailable.items():
            print(f"  [BLOCKED] {alg_name}: {reason}")
        print()

    print("=== MODEL COMPARISON TABLE (5-Fold CV & Held-Out Test Set) ===")
    print(results_df.to_string(index=False))

    print("\n=== TEST SET CONFUSION MATRICES ===")
    for name, cm in conf_matrices.items():
        print(
            f"  {name:32s} -> TN={cm['tn']:4d}, FP={cm['fp']:4d}, FN={cm['fn']:4d}, TP={cm['tp']:4d}"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_churn_model.joblib"
    prep_path = MODELS_DIR / "preprocessor.joblib"
    comparison_path = MODELS_DIR / "model_comparison.csv"
    metadata_path = MODELS_DIR / "model_metadata.json"

    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, prep_path)
    results_df.to_csv(comparison_path, index=False)

    best_row = results_df[results_df["Model"] == best_name].iloc[0].to_dict()
    metadata = {
        "best_model_name": best_name,
        "feature_names": X_train.columns.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "best_model_metrics": best_row,
        "best_model_confusion_matrix": conf_matrices[best_name],
        "all_confusion_matrices": conf_matrices,
        "unavailable_algorithms": unavailable,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSelected Best Model: {best_name}")
    print(f"Saved model:        {model_path}")
    print(f"Saved preprocessor: {prep_path}")
    print(f"Saved comparison:   {comparison_path}")
    print(f"Saved metadata:     {metadata_path}")


if __name__ == "__main__":
    run_training_pipeline()
