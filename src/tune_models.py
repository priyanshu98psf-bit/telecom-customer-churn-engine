"""Hyperparameter Optimization for Upgrade Phase 2.

Applies ``GridSearchCV`` and ``RandomizedSearchCV`` with 5-fold stratified
cross-validation on the training split (``X_train``, ``y_train``) to tune key
churn classification models without data leakage, compares before-vs-after
performance on both CV and the held-out test set, and updates ``models/`` if a
tuned model beats the baseline champion.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import prepare_train_test_splits
from src.train_models import ensure_lightgbm_dll_path

ensure_lightgbm_dll_path()
from lightgbm import LGBMClassifier  # noqa: E402

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def _build_tuning_specs(scale_pos_weight: float) -> List[Dict[str, Any]]:
    """Define baseline estimators, search strategies, and parameter spaces."""
    return [
        {
            "name": "Logistic Regression (Balanced)",
            "search_method": "GridSearchCV",
            "baseline": LogisticRegression(
                class_weight="balanced", C=1.0, max_iter=1000, random_state=42
            ),
            "estimator": LogisticRegression(
                class_weight="balanced", max_iter=1500, random_state=42
            ),
            "param_space": {
                "C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
                "solver": ["lbfgs", "liblinear"],
            },
            "n_iter": None,
        },
        {
            "name": "Random Forest (Balanced)",
            "search_method": "RandomizedSearchCV",
            "baseline": RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=12,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
            "estimator": RandomForestClassifier(
                class_weight="balanced", random_state=42, n_jobs=1
            ),
            "param_space": {
                "n_estimators": [200, 300, 400],
                "max_depth": [4, 5, 6, 8, 10],
                "min_samples_leaf": [5, 8, 12, 16, 20],
                "min_samples_split": [2, 5, 10],
                "max_features": ["sqrt", "log2", 0.3],
            },
            "n_iter": 15,
        },
        {
            "name": "HistGradientBoosting (Balanced)",
            "search_method": "GridSearchCV",
            "baseline": HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=30,
                l2_regularization=3.0,
                class_weight="balanced",
                random_state=42,
            ),
            "estimator": HistGradientBoostingClassifier(
                class_weight="balanced", random_state=42
            ),
            "param_space": {
                "max_iter": [120, 180],
                "max_depth": [3, 4],
                "learning_rate": [0.03, 0.05],
                "min_samples_leaf": [20, 35],
                "l2_regularization": [3.0],
            },
            "n_iter": None,
        },
        {
            "name": "XGBoost (Weighted)",
            "search_method": "RandomizedSearchCV",
            "baseline": XGBClassifier(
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
            "estimator": XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            ),
            "param_space": {
                "n_estimators": [120, 160, 220, 280],
                "max_depth": [2, 3, 4, 5],
                "learning_rate": [0.02, 0.03, 0.05, 0.07],
                "min_child_weight": [3, 6, 10, 14],
                "subsample": [0.7, 0.8, 0.9],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_alpha": [0.0, 0.5, 1.0, 2.0],
                "reg_lambda": [1.0, 3.0, 5.0, 10.0],
            },
            "n_iter": 16,
        },
        {
            "name": "LightGBM (Balanced)",
            "search_method": "RandomizedSearchCV",
            "baseline": LGBMClassifier(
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
            ),
            "estimator": LGBMClassifier(
                class_weight="balanced", random_state=42, n_jobs=1, verbose=-1
            ),
            "param_space": {
                "n_estimators": [120, 160, 220, 300],
                "max_depth": [3, 4, 5, 6],
                "num_leaves": [7, 12, 15, 24, 31],
                "learning_rate": [0.02, 0.03, 0.05, 0.07],
                "min_child_samples": [15, 25, 35, 50],
                "subsample": [0.7, 0.8, 0.9],
                "colsample_bytree": [0.6, 0.8, 1.0],
                "reg_alpha": [0.0, 0.5, 1.0, 2.0],
                "reg_lambda": [1.0, 3.0, 5.0, 10.0],
            },
            "n_iter": 16,
        },
    ]


def _evaluate_single_estimator(
    estimator: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
    scoring: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Evaluate a fitted or unfitted estimator via 5-fold CV and held-out test metrics."""
    cv_res = cross_validate(estimator, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    train_prob = estimator.predict_proba(X_train)[:, 1]
    test_pred = estimator.predict(X_test)
    test_prob = estimator.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

    train_auc = roc_auc_score(y_train, train_prob)
    test_auc = roc_auc_score(y_test, test_prob)

    metrics = {
        "CV_Recall": round(float(cv_res["test_recall"].mean()), 4),
        "CV_F1": round(float(cv_res["test_f1"].mean()), 4),
        "CV_ROC_AUC": round(float(cv_res["test_roc_auc"].mean()), 4),
        "Accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "Precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(test_auc), 4),
        "PR_AUC": round(float(average_precision_score(y_test, test_prob)), 4),
        "Train_ROC_AUC": round(float(train_auc), 4),
        "Overfit_Gap_AUC": round(float(train_auc - test_auc), 4),
        "Train_Time_s": round(float(train_time), 3),
    }
    cm = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return metrics, cm


def run_hyperparameter_optimization() -> None:
    """Tune selected models, display before/after table, and update best model if improved."""
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_splits(cleaned_df)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    specs = _build_tuning_specs(scale_pos_weight)
    comparison_rows: List[Dict[str, Any]] = []
    best_params_record: Dict[str, Any] = {}
    tuned_models: Dict[str, Any] = {}
    tuned_cms: Dict[str, Dict[str, int]] = {}

    for spec in specs:
        name = spec["name"]
        method = spec["search_method"]
        print(f"Tuning {name} via {method}...", flush=True)

        before_metrics, _ = _evaluate_single_estimator(
            spec["baseline"], X_train, X_test, y_train, y_test, cv, scoring
        )

        t_search = time.perf_counter()
        if method == "GridSearchCV":
            search = GridSearchCV(
                estimator=spec["estimator"],
                param_grid=spec["param_space"],
                scoring="roc_auc",
                refit=True,
                cv=cv,
                n_jobs=-1,
            )
        else:
            search = RandomizedSearchCV(
                estimator=spec["estimator"],
                param_distributions=spec["param_space"],
                n_iter=int(spec["n_iter"]),
                scoring="roc_auc",
                refit=True,
                cv=cv,
                random_state=42,
                n_jobs=-1,
            )

        search.fit(X_train, y_train)
        search_time = time.perf_counter() - t_search
        print(f"  Completed {name} in {search_time:.1f}s | Best CV ROC-AUC={search.best_score_:.4f}", flush=True)
        best_est = search.best_estimator_

        after_metrics, after_cm = _evaluate_single_estimator(
            best_est, X_train, X_test, y_train, y_test, cv, scoring
        )

        tuned_models[name] = best_est
        tuned_cms[name] = after_cm

        best_params_record[name] = {
            "search_method": method,
            "search_time_s": round(float(search_time), 2),
            "best_params": search.best_params_,
            "before": before_metrics,
            "after": after_metrics,
        }

        comparison_rows.append({"Model": name, "Stage": "Before (Baseline)", "Search": "-", **before_metrics})
        comparison_rows.append({"Model": name, "Stage": "After (Tuned)", "Search": method, **after_metrics})

    comp_df = pd.DataFrame(comparison_rows)

    print("\n=== BEFORE vs. AFTER HYPERPARAMETER OPTIMIZATION ===")
    print(comp_df.to_string(index=False))

    print("\n=== BEST HYPERPARAMETERS FOUND ===")
    for model_name, info in best_params_record.items():
        delta_auc = info["after"]["CV_ROC_AUC"] - info["before"]["CV_ROC_AUC"]
        delta_f1 = info["after"]["CV_F1"] - info["before"]["CV_F1"]
        print(
            f"  {model_name} [{info['search_method']} in {info['search_time_s']}s] "
            f"(dCV_AUC={delta_auc:+.4f}, dCV_F1={delta_f1:+.4f}):"
        )
        print(f"    {info['best_params']}")

    # Select best tuned model using the same CV composite (0.5 * CV_ROC_AUC + 0.5 * CV_F1)
    after_df = comp_df[comp_df["Stage"] == "After (Tuned)"].copy()
    after_df["Selection_Score"] = 0.5 * after_df["CV_ROC_AUC"] + 0.5 * after_df["CV_F1"]
    winner_row = after_df.sort_values(
        by=["Selection_Score", "CV_Recall"], ascending=False
    ).iloc[0]
    winner_name = str(winner_row["Model"])
    winner_score = float(winner_row["Selection_Score"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_csv_path = MODELS_DIR / "tuning_comparison.csv"
    params_json_path = MODELS_DIR / "best_params.json"
    comp_df.to_csv(tuning_csv_path, index=False)
    params_json_path.write_text(json.dumps(best_params_record, indent=2), encoding="utf-8")

    # Compare tuned winner against existing Phase 1 champion
    metadata_path = MODELS_DIR / "model_metadata.json"
    existing_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    prev_metrics = existing_meta["best_model_metrics"]
    prev_score = 0.5 * float(prev_metrics["CV_ROC_AUC"]) + 0.5 * float(prev_metrics["CV_F1"])

    print(
        f"\nTuned Winner: {winner_name} (Composite={winner_score:.4f}) "
        f"vs Existing Champion: {existing_meta['best_model_name']} (Composite={prev_score:.4f})"
    )

    if winner_score >= prev_score:
        winner_model = tuned_models[winner_name]
        winner_model.fit(X_train, y_train)

        t_inf = time.perf_counter()
        _ = winner_model.predict_proba(X_test)[:, 1]
        infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)

        joblib.dump(winner_model, MODELS_DIR / "best_churn_model.joblib")
        joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")

        winner_metrics_dict = {
            "Model": f"{winner_name} (Tuned)",
            "CV_Recall": float(winner_row["CV_Recall"]),
            "CV_F1": float(winner_row["CV_F1"]),
            "CV_ROC_AUC": float(winner_row["CV_ROC_AUC"]),
            "Accuracy": float(winner_row["Accuracy"]),
            "Precision": float(winner_row["Precision"]),
            "Recall": float(winner_row["Recall"]),
            "F1_Score": float(winner_row["F1_Score"]),
            "ROC_AUC": float(winner_row["ROC_AUC"]),
            "PR_AUC": float(winner_row["PR_AUC"]),
            "Train_ROC_AUC": float(winner_row["Train_ROC_AUC"]),
            "Overfit_Gap_AUC": float(winner_row["Overfit_Gap_AUC"]),
            "Train_Time_s": float(winner_row["Train_Time_s"]),
            "Infer_Time_ms": infer_ms,
        }
        existing_meta["best_model_name"] = f"{winner_name} (Tuned)"
        existing_meta["best_model_metrics"] = winner_metrics_dict
        existing_meta["best_model_confusion_matrix"] = tuned_cms[winner_name]
        existing_meta["best_tuned_params"] = best_params_record[winner_name]["best_params"]
        metadata_path.write_text(json.dumps(existing_meta, indent=2), encoding="utf-8")
        print(f"Deployed tuned model as new champion: {winner_name} (Tuned)")
    else:
        print("Existing champion outperformed or matched tuned winner; keeping existing champion.")

    print(f"Saved tuning comparison: {tuning_csv_path}")
    print(f"Saved best parameters:   {params_json_path}")


if __name__ == "__main__":
    run_hyperparameter_optimization()

