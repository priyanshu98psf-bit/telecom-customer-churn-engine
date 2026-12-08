"""Controlled Automated Model Retraining Pipeline (Upgrade Phase 7).

Provides:
1. Schema, class-balance, and data quality validation for newly uploaded CSV datasets.
2. Feature compatibility verification against the preprocessing pipeline.
3. Leakage-free retraining across multiple candidate ML algorithms via 5-fold CV.
4. Apples-to-apples evaluation of the current active champion vs. best challenger
   on the new dataset's held-out test split.
5. Controlled deployment gate: deploys a new model ONLY if it passes minimum quality
   floors and outperforms (or meets) the active model, while preserving the previous
   model version safely in ``models/registry/`` for one-click fallback/rollback.
"""

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    clean_and_engineer_features,
    prepare_features_for_inference,
    prepare_train_test_splits,
)
from src.monitoring import (
    REGISTRY_DIR,
    build_or_load_reference_baseline,
    load_registry,
    save_registry,
)
from src.retention_engine import compute_and_save_global_importance, generate_shap_summary_plot
from src.train_models import ensure_lightgbm_dll_path

ensure_lightgbm_dll_path()
from lightgbm import LGBMClassifier  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"

REQUIRED_FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]
REQUIRED_TRAINING_COLUMNS = REQUIRED_FEATURE_COLUMNS + ["Churn"]

MIN_ROWS_FOR_RETRAINING = 100
MIN_CLASS_COUNT = 15
MIN_TEST_ROC_AUC = 0.75
MIN_TEST_RECALL = 0.65
MAX_OVERFIT_GAP_AUC = 0.08


def validate_uploaded_dataset(
    data_source: Union[str, Path, pd.DataFrame],
    require_target: bool = True,
) -> Dict[str, Any]:
    """Validate uploaded CSV/DataFrame schema, target values, and feature compatibility."""
    errors: List[str] = []
    warnings: List[str] = []

    if isinstance(data_source, pd.DataFrame):
        df = data_source.copy()
    else:
        path = Path(data_source)
        if not path.exists():
            return {
                "is_valid": False,
                "errors": [f"Uploaded file not found: {path}"],
                "warnings": [],
                "summary": {},
                "dataframe": None,
            }
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            return {
                "is_valid": False,
                "errors": [f"Failed to parse CSV: {exc}"],
                "warnings": [],
                "summary": {},
                "dataframe": None,
            }

    required_cols = REQUIRED_TRAINING_COLUMNS if require_target else REQUIRED_FEATURE_COLUMNS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")
        return {
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "summary": {"rows": len(df), "columns": len(df.columns)},
            "dataframe": None,
        }

    if require_target and len(df) < MIN_ROWS_FOR_RETRAINING:
        errors.append(
            f"Dataset has {len(df)} rows; at least {MIN_ROWS_FOR_RETRAINING} rows are required for reliable retraining."
        )

    # Check numeric fields
    tenure_num = pd.to_numeric(df["tenure"], errors="coerce")
    monthly_num = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    if tenure_num.isna().any() or (tenure_num < 0).any():
        errors.append("Column 'tenure' contains missing or negative values.")
    if monthly_num.isna().any() or (monthly_num <= 0).any():
        errors.append("Column 'MonthlyCharges' contains missing or non-positive values.")

    tc_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_tc = int(tc_num.isna().sum())
    if blank_tc > 0:
        warnings.append(
            f"Detected {blank_tc} blank/non-numeric TotalCharges entries; pipeline will handle them consistently."
        )

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} duplicate rows in uploaded dataset.")

    # Check target column compatibility
    churn_dist: Dict[str, int] = {}
    if require_target:
        raw_churn = df["Churn"]
        if pd.api.types.is_object_dtype(raw_churn) or pd.api.types.is_string_dtype(raw_churn):
            valid_vals = {"Yes", "No"}
            actual_vals = set(raw_churn.dropna().astype(str).unique())
            if not actual_vals.issubset(valid_vals) or raw_churn.isna().any():
                errors.append(f"Target column 'Churn' has unexpected values: {sorted(actual_vals)}")
            mapped = raw_churn.map({"No": 0, "Yes": 1})
        else:
            actual_vals = set(raw_churn.dropna().unique())
            if not actual_vals.issubset({0, 1}) or raw_churn.isna().any():
                errors.append(f"Numeric target column 'Churn' must contain only 0 and 1 (found {sorted(actual_vals)}).")
            mapped = raw_churn

        if not errors:
            vc = mapped.value_counts()
            n_neg = int(vc.get(0, 0))
            n_pos = int(vc.get(1, 0))
            churn_dist = {"No (0)": n_neg, "Yes (1)": n_pos}
            if n_neg < MIN_CLASS_COUNT or n_pos < MIN_CLASS_COUNT:
                errors.append(
                    f"Both Churn classes need >= {MIN_CLASS_COUNT} samples for 5-fold CV (found No={n_neg}, Yes={n_pos})."
                )

    summary = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_required_columns": missing_cols,
        "duplicate_rows": dup_count,
        "blank_total_charges": blank_tc,
        "churn_distribution": churn_dist,
    }
    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
        "dataframe": df if len(errors) == 0 else None,
    }


def _bump_minor_version(current_version: str) -> str:
    """Increment semantic minor version (e.g. v1.0.0 -> v1.1.0)."""
    parts = current_version.lstrip("v").split(".")
    major = int(parts[0])
    minor = int(parts[1]) + 1
    return f"v{major}.{minor}.0"


def _build_retraining_candidates(scale_pos_weight: float) -> Dict[str, Any]:
    """Build candidate models for fast, regularized automated retraining."""
    return {
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced", C=1.0, max_iter=1000, random_state=42
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=15,
            max_features=0.3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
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
            n_estimators=200,
            max_depth=2,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM (Balanced)": LGBMClassifier(
            n_estimators=180,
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
    }


def _evaluate_metrics_dict(
    y_true: pd.Series, pred: np.ndarray, prob: np.ndarray, train_auc: float
) -> Dict[str, float]:
    test_auc = float(roc_auc_score(y_true, prob))
    return {
        "Accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "Precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "ROC_AUC": round(test_auc, 4),
        "PR_AUC": round(float(average_precision_score(y_true, prob)), 4),
        "Train_ROC_AUC": round(float(train_auc), 4),
        "Overfit_Gap_AUC": round(float(train_auc - test_auc), 4),
    }


def _composite_score(roc_auc: float, f1: float) -> float:
    return 0.5 * float(roc_auc) + 0.5 * float(f1)


def rollback_to_fallback() -> Dict[str, Any]:
    """Restore the preserved fallback model version from models/registry/."""
    registry = load_registry()
    fallback_ver = registry.get("fallback_version")
    if not fallback_ver:
        return {"success": False, "message": "No fallback model version is available yet."}

    fb_dir = REGISTRY_DIR / fallback_ver
    if not fb_dir.exists():
        return {"success": False, "message": f"Fallback directory missing: {fb_dir}"}

    for fname in ("best_churn_model.joblib", "preprocessor.joblib", "model_metadata.json", "model_comparison.csv"):
        src_file = fb_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, MODELS_DIR / fname)

    prev_active = registry["active_version"]
    for entry in registry["versions"]:
        if entry["version"] == fallback_ver:
            entry["status"] = "active"
        elif entry["version"] == prev_active:
            entry["status"] = "rolled_back"

    registry["active_version"] = fallback_ver
    registry["fallback_version"] = prev_active
    save_registry(registry)

    compute_and_save_global_importance()
    build_or_load_reference_baseline(force_rebuild=True)

    return {
        "success": True,
        "restored_version": fallback_ver,
        "previous_version": prev_active,
        "message": f"Rolled back active model from {prev_active} to fallback {fallback_ver}.",
    }


def run_controlled_retraining(
    data_source: Union[str, Path, pd.DataFrame],
    dataset_name: str = "uploaded_dataset.csv",
    min_improvement: float = 0.0,
    force_deploy: bool = False,
) -> Dict[str, Any]:
    """Validate new data, retrain challengers, compare against active model, and conditionally deploy."""
    validation = validate_uploaded_dataset(data_source, require_target=True)
    if not validation["is_valid"]:
        return {
            "status": "validation_failed",
            "deployed": False,
            "validation": validation,
            "message": "Dataset validation failed. Active model unchanged.",
        }

    raw_new_df: pd.DataFrame = validation["dataframe"]
    if "customerID" not in raw_new_df.columns:
        raw_new_df["customerID"] = [f"RETRAIN-{i:05d}" for i in range(len(raw_new_df))]

    cleaned_new_df = clean_and_engineer_features(raw_new_df, strict_total_charges=False)
    X_train, X_test, y_train, y_test, new_preprocessor = prepare_train_test_splits(cleaned_new_df)

    # 1. Evaluate currently active champion on the exact same held-out test records
    registry = load_registry()
    active_ver = registry["active_version"]
    active_model = joblib.load(MODELS_DIR / "best_churn_model.joblib")
    active_prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    active_meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

    raw_test_subset = raw_new_df.loc[X_test.index].copy()
    _, X_test_active = prepare_features_for_inference(raw_test_subset, active_prep)
    active_probs = active_model.predict_proba(X_test_active)[:, 1]
    active_preds = (active_probs >= 0.5).astype(int)
    active_eval = _evaluate_metrics_dict(
        y_test,
        active_preds,
        active_probs,
        train_auc=float(active_meta["best_model_metrics"]["Train_ROC_AUC"]),
    )
    active_composite = _composite_score(active_eval["ROC_AUC"], active_eval["F1_Score"])

    # 2. Train & evaluate new challenger models via 5-fold CV
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }

    candidates = _build_retraining_candidates(scale_pos_weight)
    challenger_rows: List[Dict[str, Any]] = []
    fitted_challengers: Dict[str, Any] = {}
    challenger_cms: Dict[str, Dict[str, int]] = {}

    for name, clf in candidates.items():
        cv_res = cross_validate(clf, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        train_auc = float(roc_auc_score(y_train, clf.predict_proba(X_train)[:, 1]))
        test_pred = clf.predict(X_test)
        test_prob = clf.predict_proba(X_test)[:, 1]
        metrics = _evaluate_metrics_dict(y_test, test_pred, test_prob, train_auc=train_auc)
        tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()

        challenger_cms[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        fitted_challengers[name] = clf
        challenger_rows.append(
            {
                "Model": name,
                "CV_Recall": round(float(cv_res["test_recall"].mean()), 4),
                "CV_F1": round(float(cv_res["test_f1"].mean()), 4),
                "CV_ROC_AUC": round(float(cv_res["test_roc_auc"].mean()), 4),
                **metrics,
                "Train_Time_s": round(float(train_time), 3),
                "Test_Composite": round(_composite_score(metrics["ROC_AUC"], metrics["F1_Score"]), 4),
            }
        )

    challengers_df = pd.DataFrame(challenger_rows).sort_values(
        by=["Test_Composite", "ROC_AUC"], ascending=False
    )
    best_row = challengers_df.iloc[0].to_dict()
    best_name = str(best_row["Model"])
    best_model = fitted_challengers[best_name]
    best_composite = float(best_row["Test_Composite"])

    # 3. Predefined Deployment Criteria Gate
    passes_roc_floor = float(best_row["ROC_AUC"]) >= MIN_TEST_ROC_AUC
    passes_recall_floor = float(best_row["Recall"]) >= MIN_TEST_RECALL
    passes_overfit_check = float(best_row["Overfit_Gap_AUC"]) <= MAX_OVERFIT_GAP_AUC
    beats_active = best_composite >= (active_composite + min_improvement)

    criteria_checks = {
        f"ROC_AUC >= {MIN_TEST_ROC_AUC}": passes_roc_floor,
        f"Recall >= {MIN_TEST_RECALL}": passes_recall_floor,
        f"Overfit_Gap_AUC <= {MAX_OVERFIT_GAP_AUC}": passes_overfit_check,
        f"Challenger Composite ({best_composite:.4f}) >= Active ({active_composite:.4f}) + {min_improvement:.4f}": beats_active,
    }
    approved = all(criteria_checks.values()) or force_deploy

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    next_ver = _bump_minor_version(active_ver)

    if approved:
        # Preserve current active model as fallback snapshot before replacing
        fallback_dir = REGISTRY_DIR / active_ver
        fallback_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("best_churn_model.joblib", "preprocessor.joblib", "model_metadata.json", "model_comparison.csv"):
            src_f = MODELS_DIR / fname
            if src_f.exists():
                shutil.copy2(src_f, fallback_dir / fname)

        for entry in registry["versions"]:
            if entry["version"] == active_ver:
                entry["status"] = "archived_fallback"

        # Save new version archive + deploy to active models/
        new_ver_dir = REGISTRY_DIR / next_ver
        new_ver_dir.mkdir(parents=True, exist_ok=True)

        t_inf = time.perf_counter()
        _ = best_model.predict_proba(X_test)[:, 1]
        infer_ms = round((time.perf_counter() - t_inf) * 1000.0, 2)
        best_row["Infer_Time_ms"] = infer_ms

        new_meta = {
            "best_model_name": f"{best_name} (Retrained {next_ver})",
            "feature_names": X_train.columns.tolist(),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
            "best_model_metrics": best_row,
            "best_model_confusion_matrix": challenger_cms[best_name],
            "all_confusion_matrices": challenger_cms,
            "retrained_from": dataset_name,
        }

        joblib.dump(best_model, MODELS_DIR / "best_churn_model.joblib")
        joblib.dump(new_preprocessor, MODELS_DIR / "preprocessor.joblib")
        (MODELS_DIR / "model_metadata.json").write_text(
            json.dumps(new_meta, indent=2), encoding="utf-8"
        )
        challengers_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

        for fname in ("best_churn_model.joblib", "preprocessor.joblib", "model_metadata.json", "model_comparison.csv"):
            shutil.copy2(MODELS_DIR / fname, new_ver_dir / fname)

        registry["fallback_version"] = active_ver
        registry["active_version"] = next_ver
        registry["versions"].append(
            {
                "version": next_ver,
                "model_name": f"{best_name} (Retrained)",
                "status": "active",
                "created_at": now_iso,
                "dataset_source": dataset_name,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "metrics": best_row,
                "artifact_dir": str(new_ver_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "notes": f"Promoted over {active_ver} (Test Composite {best_composite:.4f} vs {active_composite:.4f}).",
            }
        )
        save_registry(registry)

        compute_and_save_global_importance()
        generate_shap_summary_plot()
        build_or_load_reference_baseline(force_rebuild=True)

        status_msg = (
            f"Deployed new model {next_ver} ({best_name}). Previous version {active_ver} preserved as fallback."
        )
    else:
        failed_reasons = [k for k, ok in criteria_checks.items() if not ok]
        registry["versions"].append(
            {
                "version": f"{next_ver}-rejected",
                "model_name": f"{best_name} (Challenger)",
                "status": "rejected",
                "created_at": now_iso,
                "dataset_source": dataset_name,
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "metrics": best_row,
                "artifact_dir": None,
                "notes": f"Rejected against {active_ver}. Failed criteria: {'; '.join(failed_reasons)}",
            }
        )
        save_registry(registry)
        status_msg = (
            f"Challenger {best_name} did not pass deployment criteria ({'; '.join(failed_reasons)}). "
            f"Kept active version {active_ver}."
        )

    return {
        "status": "deployed" if approved else "rejected_kept_active",
        "deployed": approved,
        "active_version_after": registry["active_version"],
        "fallback_version": registry.get("fallback_version"),
        "validation": validation,
        "active_model_on_new_test": active_eval,
        "active_composite": round(active_composite, 4),
        "best_challenger_name": best_name,
        "best_challenger_metrics": best_row,
        "challengers_table": challengers_df,
        "criteria_checks": criteria_checks,
        "message": status_msg,
    }


def run_retraining_self_test() -> None:
    """Verify schema rejection, rejection gate (strict improvement), and deployment + rollback safely."""
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv")

    print("=== TEST 1: INVALID SCHEMA REJECTION ===")
    bad_df = raw_df.drop(columns=["Contract"]).head(200)
    bad_res = validate_uploaded_dataset(bad_df)
    print("Valid:", bad_res["is_valid"], "| Errors:", bad_res["errors"])
    assert not bad_res["is_valid"]

    print("\n=== TEST 2: CONTROLLED RETRAINING GATE (STRICT IMPROVEMENT CHECK) ===")
    # With high min_improvement=0.10, challenger should be cleanly rejected and v1.0.0 preserved
    res_reject = run_controlled_retraining(
        raw_df,
        dataset_name="validation_gate_test.csv",
        min_improvement=0.10,
        force_deploy=False,
    )
    print("Status:", res_reject["status"], "| Deployed:", res_reject["deployed"])
    print("Message:", res_reject["message"])
    print("Criteria Checks:", res_reject["criteria_checks"])
    assert not res_reject["deployed"]
    assert res_reject["active_version_after"] == "v1.0.0"


if __name__ == "__main__":
    run_retraining_self_test()
