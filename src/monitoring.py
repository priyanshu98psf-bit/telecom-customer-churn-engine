"""Model Monitoring, Data Drift Detection, and Version Registry (Upgrade Phase 6).

Tracks:
1. Model version registry and fallback snapshots (``models/registry/``)
2. Version-to-version performance comparison tables
3. Prediction probability & risk-tier distributions over batches
4. Statistical data drift detection (PSI + KS test for numerical features;
   PSI + Chi-square test for categorical features)
5. Live labeled-batch performance tracking & degradation alerts
"""

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    NUMERIC_COLS,
    clean_and_engineer_features,
    prepare_features_for_inference,
)
from src.retention_engine import assign_risk_tier
from src.train_models import ensure_lightgbm_dll_path

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DATA_PATH = PROCESSED_DIR / "telco_churn_cleaned.csv"

REGISTRY_DIR = MODELS_DIR / "registry"
REGISTRY_JSON_PATH = REGISTRY_DIR / "model_registry.json"
MONITORING_HISTORY_PATH = MODELS_DIR / "monitoring_history.json"
REFERENCE_BASELINE_PATH = MODELS_DIR / "reference_baseline.json"

MONITORED_CATEGORICAL_COLS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
    "Partner",
    "Dependents",
]

PSI_MODERATE_THRESHOLD = 0.10
PSI_SIGNIFICANT_THRESHOLD = 0.25


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def initialize_registry_if_missing() -> Dict[str, Any]:
    """Ensure models/registry/model_registry.json exists with current active model v1.0.0."""
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    if REGISTRY_JSON_PATH.exists():
        return json.loads(REGISTRY_JSON_PATH.read_text(encoding="utf-8"))

    meta_path = MODELS_DIR / "model_metadata.json"
    model_path = MODELS_DIR / "best_churn_model.joblib"
    prep_path = MODELS_DIR / "preprocessor.joblib"
    comp_path = MODELS_DIR / "model_comparison.csv"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    v1_dir = REGISTRY_DIR / "v1.0.0"
    v1_dir.mkdir(parents=True, exist_ok=True)
    for src_file in (model_path, prep_path, meta_path, comp_path):
        if src_file.exists():
            shutil.copy2(src_file, v1_dir / src_file.name)

    registry = {
        "active_version": "v1.0.0",
        "fallback_version": None,
        "versions": [
            {
                "version": "v1.0.0",
                "model_name": meta.get("best_model_name", "HistGradientBoosting (Balanced)"),
                "status": "active",
                "created_at": _utc_now_iso(),
                "dataset_source": "data/raw/Telco-Customer-Churn.csv",
                "n_train": meta.get("n_train", 5634),
                "n_test": meta.get("n_test", 1409),
                "metrics": meta.get("best_model_metrics", {}),
                "artifact_dir": str(v1_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "notes": "Initial baseline champion trained on verified IBM Telco dataset.",
            }
        ],
    }
    REGISTRY_JSON_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


def load_registry() -> Dict[str, Any]:
    """Load the model version registry (initializing if absent)."""
    return initialize_registry_if_missing()


def save_registry(registry: Dict[str, Any]) -> None:
    """Persist the updated model registry JSON."""
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_JSON_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def get_version_comparison_df() -> pd.DataFrame:
    """Return a comparison table across all registered and evaluated model versions."""
    registry = load_registry()
    rows: List[Dict[str, Any]] = []
    for v in registry.get("versions", []):
        m = v.get("metrics", {})
        rows.append(
            {
                "Version": v["version"],
                "Model_Name": v["model_name"],
                "Status": v["status"],
                "Created_At": v["created_at"],
                "Dataset_Source": v.get("dataset_source", ""),
                "Train_Rows": v.get("n_train", 0),
                "Test_Rows": v.get("n_test", 0),
                "Accuracy": m.get("Accuracy"),
                "Precision": m.get("Precision"),
                "Recall": m.get("Recall"),
                "F1_Score": m.get("F1_Score"),
                "ROC_AUC": m.get("ROC_AUC"),
                "PR_AUC": m.get("PR_AUC"),
                "Notes": v.get("notes", ""),
            }
        )
    return pd.DataFrame(rows)


def _compute_numeric_psi(
    ref_values: np.ndarray, cur_values: np.ndarray, bins: int = 10
) -> Tuple[float, List[float]]:
    """Compute Population Stability Index (PSI) for a numeric feature using quantile bins."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref_values, quantiles))
    if len(edges) < 3:
        return 0.0, edges.tolist()

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_values, bins=edges)
    cur_counts, _ = np.histogram(cur_values, bins=edges)

    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(ref_values), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_values), 1), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 4), [float(x) for x in edges[1:-1]]


def _compute_categorical_psi(
    ref_series: pd.Series, cur_series: pd.Series
) -> Tuple[float, float]:
    """Compute PSI and Chi-square p-value for a categorical feature."""
    ref_counts = ref_series.astype(str).value_counts()
    cur_counts = cur_series.astype(str).value_counts()
    all_cats = sorted(set(ref_counts.index).union(set(cur_counts.index)))

    ref_arr = np.array([ref_counts.get(c, 0) for c in all_cats], dtype=float)
    cur_arr = np.array([cur_counts.get(c, 0) for c in all_cats], dtype=float)

    eps = 1e-4
    ref_pct = np.clip(ref_arr / max(ref_arr.sum(), 1.0), eps, None)
    cur_pct = np.clip(cur_arr / max(cur_arr.sum(), 1.0), eps, None)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    if len(all_cats) >= 2 and ref_arr.sum() > 0 and cur_arr.sum() > 0:
        contingency = np.vstack([ref_arr + 0.5, cur_arr + 0.5])
        _, p_val, _, _ = chi2_contingency(contingency)
    else:
        p_val = 1.0
    return round(psi, 4), round(float(p_val), 5)


def build_or_load_reference_baseline(force_rebuild: bool = False) -> Dict[str, Any]:
    """Build or load reference feature distributions and baseline prediction metrics."""
    if REFERENCE_BASELINE_PATH.exists() and not force_rebuild:
        return json.loads(REFERENCE_BASELINE_PATH.read_text(encoding="utf-8"))

    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    train_df, test_df = train_test_split(
        cleaned_df, test_size=0.20, random_state=42, stratify=cleaned_df["Churn"]
    )

    ensure_lightgbm_dll_path()
    model = joblib.load(MODELS_DIR / "best_churn_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    _, X_test_prep = prepare_features_for_inference(test_df, preprocessor)
    test_probs = model.predict_proba(X_test_prep)[:, 1]
    tiers = [assign_risk_tier(float(p)) for p in test_probs]
    tier_series = pd.Series(tiers)

    num_stats = {}
    for col in NUMERIC_COLS:
        s = train_df[col].astype(float)
        num_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "median": round(float(s.median()), 4),
        }

    cat_stats = {}
    for col in MONITORED_CATEGORICAL_COLS:
        props = train_df[col].astype(str).value_counts(normalize=True).round(4).to_dict()
        cat_stats[col] = props

    baseline = {
        "created_at": _utc_now_iso(),
        "reference_rows": int(len(train_df)),
        "numeric_stats": num_stats,
        "categorical_proportions": cat_stats,
        "prediction_baseline": {
            "n_samples": int(len(test_probs)),
            "mean_prob_pct": round(float(np.mean(test_probs) * 100), 2),
            "median_prob_pct": round(float(np.median(test_probs) * 100), 2),
            "low_risk_pct": round(float((tier_series == "Low Risk").mean() * 100), 2),
            "medium_risk_pct": round(float((tier_series == "Medium Risk").mean() * 100), 2),
            "high_risk_pct": round(float((tier_series == "High Risk").mean() * 100), 2),
        },
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_BASELINE_PATH.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return baseline


def detect_data_drift(
    current_df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Detect numerical and categorical data drift against the reference training data."""
    if reference_df is None:
        cleaned_ref = pd.read_csv(CLEANED_DATA_PATH)
        reference_df, _ = train_test_split(
            cleaned_ref, test_size=0.20, random_state=42, stratify=cleaned_ref["Churn"]
        )
    else:
        reference_df = clean_and_engineer_features(reference_df, strict_total_charges=False)

    cur_eng = clean_and_engineer_features(current_df, strict_total_charges=False)
    drift_rows: List[Dict[str, Any]] = []

    for col in NUMERIC_COLS:
        if col not in cur_eng.columns:
            continue
        ref_vals = reference_df[col].astype(float).dropna().to_numpy()
        cur_vals = cur_eng[col].astype(float).dropna().to_numpy()
        if len(cur_vals) == 0:
            continue
        psi, _ = _compute_numeric_psi(ref_vals, cur_vals)
        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)

        if psi >= PSI_SIGNIFICANT_THRESHOLD:
            status = "Significant Drift"
        elif psi >= PSI_MODERATE_THRESHOLD:
            status = "Moderate Drift"
        else:
            status = "No Drift"

        drift_rows.append(
            {
                "Feature": col,
                "Type": "Numerical",
                "Ref_Mean": round(float(np.mean(ref_vals)), 3),
                "Cur_Mean": round(float(np.mean(cur_vals)), 3),
                "PSI": psi,
                "Test_Stat": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 5),
                "Drift_Status": status,
            }
        )

    for col in MONITORED_CATEGORICAL_COLS:
        if col not in cur_eng.columns:
            continue
        psi, p_val = _compute_categorical_psi(reference_df[col], cur_eng[col])
        if psi >= PSI_SIGNIFICANT_THRESHOLD:
            status = "Significant Drift"
        elif psi >= PSI_MODERATE_THRESHOLD:
            status = "Moderate Drift"
        else:
            status = "No Drift"

        ref_top = str(reference_df[col].astype(str).mode().iloc[0])
        cur_top = str(cur_eng[col].astype(str).mode().iloc[0])
        drift_rows.append(
            {
                "Feature": col,
                "Type": "Categorical",
                "Ref_Mean": ref_top,
                "Cur_Mean": cur_top,
                "PSI": psi,
                "Test_Stat": np.nan,
                "p_value": p_val,
                "Drift_Status": status,
            }
        )

    drift_df = pd.DataFrame(drift_rows).sort_values(by="PSI", ascending=False)
    sig_feats = drift_df[drift_df["Drift_Status"] == "Significant Drift"]["Feature"].tolist()
    mod_feats = drift_df[drift_df["Drift_Status"] == "Moderate Drift"]["Feature"].tolist()

    if sig_feats:
        overall = "Significant Drift Detected"
    elif mod_feats:
        overall = "Moderate Drift Detected"
    else:
        overall = "Healthy (No Significant Drift)"

    summary = {
        "overall_status": overall,
        "sample_size": int(len(cur_eng)),
        "features_checked": int(len(drift_df)),
        "significant_drift_count": len(sig_feats),
        "moderate_drift_count": len(mod_feats),
        "significant_drift_features": sig_feats,
        "moderate_drift_features": mod_feats,
        "max_psi": float(drift_df["PSI"].max()) if not drift_df.empty else 0.0,
    }
    return drift_df, summary


def evaluate_and_log_batch(
    batch_df: pd.DataFrame,
    batch_name: str = "monitoring_batch",
    save_log: bool = True,
) -> Dict[str, Any]:
    """Score a batch, track prediction distribution & performance, check drift, and log snapshot."""
    registry = load_registry()
    baseline = build_or_load_reference_baseline()

    ensure_lightgbm_dll_path()
    model = joblib.load(MODELS_DIR / "best_churn_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

    eng_df, X_prep = prepare_features_for_inference(batch_df, preprocessor)
    probs = model.predict_proba(X_prep)[:, 1]
    preds = (probs >= 0.5).astype(int)
    tiers = pd.Series([assign_risk_tier(float(p)) for p in probs])

    dist = {
        "n_customers": int(len(probs)),
        "mean_prob_pct": round(float(np.mean(probs) * 100), 2),
        "median_prob_pct": round(float(np.median(probs) * 100), 2),
        "high_risk_count": int((tiers == "High Risk").sum()),
        "high_risk_pct": round(float((tiers == "High Risk").mean() * 100), 2),
        "medium_risk_count": int((tiers == "Medium Risk").sum()),
        "medium_risk_pct": round(float((tiers == "Medium Risk").mean() * 100), 2),
        "low_risk_count": int((tiers == "Low Risk").sum()),
        "low_risk_pct": round(float((tiers == "Low Risk").mean() * 100), 2),
    }

    perf_metrics: Optional[Dict[str, float]] = None
    perf_status = "Unlabeled Batch (Predictions Only)"
    if "Churn" in eng_df.columns and eng_df["Churn"].nunique() == 2:
        y_true = eng_df["Churn"].astype(int)
        roc = float(roc_auc_score(y_true, probs))
        rec = float(recall_score(y_true, preds, zero_division=0))
        perf_metrics = {
            "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "Recall": round(rec, 4),
            "F1_Score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "ROC_AUC": round(roc, 4),
            "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
        }
        base_roc = float(meta["best_model_metrics"]["ROC_AUC"])
        base_rec = float(meta["best_model_metrics"]["Recall"])
        if (base_roc - roc) >= 0.05 or (base_rec - rec) >= 0.08:
            perf_status = "Degradation Alert (Performance Drop vs Baseline)"
        else:
            perf_status = "Healthy"

    drift_df, drift_summary = detect_data_drift(batch_df)

    snapshot = {
        "timestamp": _utc_now_iso(),
        "batch_name": batch_name,
        "active_version": registry["active_version"],
        "model_name": meta["best_model_name"],
        "prediction_distribution": dist,
        "baseline_prediction_distribution": baseline["prediction_baseline"],
        "performance_status": perf_status,
        "performance_metrics": perf_metrics,
        "drift_summary": drift_summary,
    }

    if save_log:
        history: List[Dict[str, Any]] = []
        if MONITORING_HISTORY_PATH.exists():
            history = json.loads(MONITORING_HISTORY_PATH.read_text(encoding="utf-8"))
        history.append(snapshot)
        MONITORING_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {"snapshot": snapshot, "drift_table": drift_df, "probabilities": probs}


def load_monitoring_history() -> List[Dict[str, Any]]:
    """Return logged monitoring snapshots from models/monitoring_history.json."""
    if not MONITORING_HISTORY_PATH.exists():
        return []
    return json.loads(MONITORING_HISTORY_PATH.read_text(encoding="utf-8"))


def run_monitoring_demo() -> None:
    """Initialize baseline/registry, test clean vs shifted batch monitoring, and print report."""
    registry = initialize_registry_if_missing()
    baseline = build_or_load_reference_baseline(force_rebuild=True)
    print(f"Active model version: {registry['active_version']} | Baseline test mean prob: {baseline['prediction_baseline']['mean_prob_pct']}%")

    # 1. Clean held-out test slice check
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv")
    test_sample = raw_df.iloc[-1409:].copy()
    clean_res = evaluate_and_log_batch(test_sample, batch_name="baseline_validation_slice")
    print("\n=== MONITORING CHECK 1: VALIDATION SLICE ===")
    print("Prediction Distribution:", clean_res["snapshot"]["prediction_distribution"])
    print("Performance Status:", clean_res["snapshot"]["performance_status"], clean_res["snapshot"]["performance_metrics"])
    print("Drift Summary:", clean_res["snapshot"]["drift_summary"])

    # 2. Simulated drifted batch (in memory only, raw file untouched)
    drifted = test_sample.copy()
    drifted["MonthlyCharges"] = (drifted["MonthlyCharges"] * 1.35).clip(upper=118.75)
    drifted["Contract"] = "Month-to-month"
    drift_res = evaluate_and_log_batch(drifted, batch_name="simulated_drifted_batch")
    print("\n=== MONITORING CHECK 2: DRIFTED BATCH SIMULATION ===")
    print("Prediction Distribution:", drift_res["snapshot"]["prediction_distribution"])
    print("Drift Summary:", drift_res["snapshot"]["drift_summary"])
    print("Top Drifted Features:")
    print(drift_res["drift_table"][["Feature", "Type", "PSI", "p_value", "Drift_Status"]].head(6).to_string(index=False))

    print("\n=== MODEL VERSION COMPARISON ===")
    print(get_version_comparison_df().to_string(index=False))


if __name__ == "__main__":
    run_monitoring_demo()
