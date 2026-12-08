"""Explainability and Personalized Churn Retention Engine for Phase 5.

Loads the saved model (``models/best_churn_model.joblib``), fitted preprocessor
(``models/preprocessor.joblib``), and metadata (``models/model_metadata.json``),
computes global feature importance (Permutation Importance + Mean |SHAP|), and
provides ``ChurnRetentionEngine`` to score individual customers with:
  - Exact churn probability (%)
  - Risk tier (Low Risk, Medium Risk, High Risk)
  - Top customer-specific churn drivers (via SHAP TreeExplainer)
  - Actionable, personalized retention recommendations
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import (
    NOMINAL_COLS,
    prepare_features_for_inference,
    prepare_train_test_splits,
)
from src.segmentation import DEFAULT_SEG_MODEL_PATH, CustomerSegmentationEngine

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

DEFAULT_MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
DEFAULT_PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"
GLOBAL_IMPORTANCE_PATH = MODELS_DIR / "global_feature_importance.csv"
SHAP_SUMMARY_PLOT_PATH = MODELS_DIR / "shap_summary_plot.png"
SAMPLE_IMPACT_PLOT_PATH = MODELS_DIR / "sample_high_risk_shap_impact.png"

RETENTION_DISCLAIMER = (
    "Note: These recommendations support prioritized retention outreach based on "
    "predicted risk and customer segment patterns; they do not guarantee customer retention."
)

LOW_RISK_MAX = 0.35
HIGH_RISK_MIN = 0.65

FRIENDLY_FEATURE_NAMES = {
    "Contract": "Contract Type",
    "tenure": "Customer Tenure (Months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "avg_monthly_spend": "Avg Historical Monthly Spend ($)",
    "charge_diff": "Monthly vs Historical Charge Diff ($)",
    "num_add_on_services": "Active Add-On Services",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "MultipleLines": "Multiple Phone Lines",
    "PaymentMethod": "Payment Method",
    "PaperlessBilling": "Paperless Billing",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "PhoneService": "Phone Service",
    "gender": "Gender",
    "is_new_customer": "New Customer (Tenure = 0)",
    "has_security_or_support": "Has Security or Tech Support",
    "is_auto_pay": "Automatic Payment Enabled",
}


def assign_risk_tier(probability: float) -> str:
    """Categorize churn probability into Low Risk, Medium Risk, or High Risk."""
    if probability >= HIGH_RISK_MIN:
        return "High Risk"
    if probability >= LOW_RISK_MAX:
        return "Medium Risk"
    return "Low Risk"


def _map_to_parent_feature(encoded_feature_name: str) -> str:
    """Map one-hot encoded column names back to their parent business feature."""
    for nom_col in NOMINAL_COLS:
        prefix = f"{nom_col}_"
        if encoded_feature_name.startswith(prefix):
            return nom_col
    return encoded_feature_name


def _format_customer_feature_value(row: pd.Series, parent_feature: str) -> str:
    """Format a customer's original value cleanly for human-readable explanations."""
    val = row.get(parent_feature, "N/A")
    if parent_feature in ("MonthlyCharges", "TotalCharges", "avg_monthly_spend", "charge_diff"):
        return f"${float(val):.2f}"
    if parent_feature == "tenure":
        return f"{int(val)} months"
    if parent_feature in ("SeniorCitizen", "is_new_customer", "has_security_or_support", "is_auto_pay"):
        return "Yes" if int(val) == 1 else "No"
    if parent_feature == "num_add_on_services":
        return f"{int(val)} / 6"
    return str(val)


def _detect_price_sensitivity(row: pd.Series, segment: str) -> Tuple[bool, str]:
    """Identify whether a customer shows price sensitivity from segment & billing signals."""
    monthly = float(row.get("MonthlyCharges", 0.0))
    charge_diff = float(row.get("charge_diff", 0.0))
    contract = str(row.get("Contract", ""))
    internet = str(row.get("InternetService", ""))

    if segment == "Price-Sensitive Customers":
        return (
            True,
            f"Assigned to Price-Sensitive Customers segment (${monthly:.2f}/mo, contract={contract}).",
        )
    if monthly >= 75.0 and (contract == "Month-to-month" or charge_diff >= 5.0 or internet == "Fiber optic"):
        return (
            True,
            f"High monthly charge (${monthly:.2f}/mo) combined with {internet} / {contract} sensitivity.",
        )
    if charge_diff >= 8.0:
        return (
            True,
            f"Current monthly bill is ${charge_diff:.2f} higher than historical average spend.",
        )
    return (
        False,
        f"No strong price-sensitivity spike detected (${monthly:.2f}/mo).",
    )


def _build_smart_retention_plan(
    row: pd.Series,
    risk_tier: str,
    segment: str,
    segment_desc: str,
    is_price_sensitive: bool,
    price_reason: str,
    top_driver_features: List[str],
) -> Dict[str, Any]:
    """Build an explainable, segment-aware retention plan without guaranteeing outcomes."""
    contract = str(row.get("Contract", ""))
    tenure = int(row.get("tenure", 0))
    monthly = float(row.get("MonthlyCharges", 0.0))
    internet = str(row.get("InternetService", "No"))
    has_internet = internet != "No"
    is_auto_pay = int(row.get("is_auto_pay", 0)) == 1
    addons = int(row.get("num_add_on_services", 0))

    rule_explanations: List[str] = []
    service_packages: List[str] = []
    prioritized_actions: List[Tuple[str, str]] = []

    # 1. Campaign selection based on risk tier + K-Means customer segment
    if risk_tier == "Low Risk":
        campaign = "Standard Loyalty & Appreciation Program"
        rule_explanations.append(
            f"IF Risk Tier == 'Low Risk' -> THEN assign '{campaign}' (Reason: avoid unnecessary discounts on stable customers)."
        )
    elif segment == "High-Value Customers":
        campaign = "VIP Concierge Save Campaign"
        rule_explanations.append(
            f"IF Segment == 'High-Value Customers' AND Risk != Low -> THEN assign '{campaign}' (Reason: protect high cumulative revenue)."
        )
    elif segment == "New Customers" or tenure <= 6:
        campaign = "Early-Life Onboarding Rescue Campaign"
        rule_explanations.append(
            f"IF Segment == 'New Customers' OR tenure <= 6 mo -> THEN assign '{campaign}' (Reason: stabilize early experience)."
        )
    elif is_price_sensitive:
        campaign = "Price-Lock & Value-Bundle Campaign"
        rule_explanations.append(
            f"IF Price-Sensitive == True -> THEN assign '{campaign}' (Reason: {price_reason})."
        )
    else:
        campaign = "Proactive Contract & Engagement Campaign"
        rule_explanations.append(
            f"IF Risk Tier == '{risk_tier}' AND Segment == '{segment}' -> THEN assign '{campaign}'."
        )

    # 2. Contract plan recommendation
    if risk_tier == "Low Risk":
        suggested_contract = f"Keep existing {contract} plan with annual loyalty perks"
    elif contract == "Month-to-month":
        if risk_tier == "High Risk" or segment == "High-Value Customers":
            suggested_contract = "Upgrade to 1-Year or 2-Year Plan (15–20% loyalty discount or 1–2 bonus months)"
        else:
            suggested_contract = "Upgrade to 1-Year Plan (10% discount for 6 months)"
        prioritized_actions.append(("Contract", f"Contract Upgrade: {suggested_contract}."))
        rule_explanations.append(
            "IF Contract == 'Month-to-month' AND elevated risk -> THEN propose term-contract upgrade incentive (Reason: month-to-month churns at 42.7% vs 2.8% on 2-year)."
        )
    elif contract == "One year":
        suggested_contract = "Early renewal into 2-Year Price-Lock Plan (10% bundle credit)"
        prioritized_actions.append(("Contract", f"Contract Renewal: {suggested_contract}."))
        rule_explanations.append(
            "IF Contract == 'One year' AND elevated risk -> THEN propose early 2-year rate-lock renewal."
        )
    else:
        suggested_contract = "Maintain Two-Year Contract; add loyalty anniversary credit"

    # 3. Service package suggestions
    if risk_tier != "Low Risk":
        if has_internet and (
            str(row.get("OnlineSecurity", "")) == "No" or str(row.get("TechSupport", "")) == "No"
        ):
            pkg = "3 months complimentary Online Security + Priority Tech Support bundle"
            service_packages.append(pkg)
            prioritized_actions.append(("OnlineSecurity", f"Service Package: Provide {pkg}."))
            rule_explanations.append(
                "IF InternetService != 'No' AND missing OnlineSecurity/TechSupport -> THEN offer security & support trial (Reason: unprotected accounts churn at >41% vs ~15%)."
            )

        if not is_auto_pay:
            pkg = "$5/month AutoPay Credit for switching to Automatic Bank Transfer or Credit Card"
            service_packages.append(pkg)
            prioritized_actions.append(("PaymentMethod", f"Billing Convenience: Offer {pkg}."))
            rule_explanations.append(
                "IF AutoPay == False -> THEN offer AutoPay bill credit (Reason: manual/electronic check shows ~45% churn vs ~16% autopay)."
            )

        if is_price_sensitive or (internet == "Fiber optic" and monthly >= 70.0):
            pkg = "12-month Loyalty Rate-Lock + $10/month Fiber Value Credit"
            service_packages.append(pkg)
            prioritized_actions.append(("MonthlyCharges", f"Price Relief: Offer {pkg}."))
            rule_explanations.append(
                f"IF Price-Sensitive OR (Fiber optic & MonthlyCharges >= $70) -> THEN offer rate-lock / bill credit (current bill ${monthly:.2f}/mo)."
            )

        if has_internet and addons <= 1:
            pkg = "50% off 3-month Online Backup + Device Protection Starter Pack"
            service_packages.append(pkg)
            prioritized_actions.append(("num_add_on_services", f"Stickiness Bundle: Cross-sell {pkg}."))
            rule_explanations.append(
                f"IF active add-ons <= 1 ({addons}/6) -> THEN cross-sell starter protection pack (Reason: multi-addon users churn significantly less)."
            )
    else:
        if not is_auto_pay:
            pkg = "Optional $5/month AutoPay convenience credit"
            service_packages.append(pkg)
            prioritized_actions.append(("PaymentMethod", f"Optional Upgrade: Suggest {pkg}."))
        else:
            service_packages.append("No extra discount package required; continue standard loyalty rewards")

    # 4. Customer support follow-up
    if risk_tier == "Low Risk":
        support_followup = "Routine quarterly satisfaction email & loyalty newsletter"
    elif segment == "High-Value Customers":
        support_followup = "Dedicated Senior Account Manager outreach within 24 hours"
        prioritized_actions.append(("TotalCharges", f"Support Follow-Up: {support_followup}."))
    elif tenure <= 6:
        support_followup = "90-Day Onboarding Check-In call & network/billing walkthrough within 48 hours"
        prioritized_actions.append(("tenure", f"Support Follow-Up: {support_followup}."))
    elif risk_tier == "High Risk":
        support_followup = "Priority Retention Specialist call + service quality audit within 48 hours"
        prioritized_actions.append(("InternetService", f"Support Follow-Up: {support_followup}."))
    else:
        support_followup = "Proactive email/SMS retention offer + optional support callback"
        prioritized_actions.append(("Support", f"Support Follow-Up: {support_followup}."))

    driver_priority = {feat: idx for idx, feat in enumerate(top_driver_features)}
    prioritized_actions.sort(key=lambda item: driver_priority.get(item[0], 999))
    flat_recommendations = [action for _, action in prioritized_actions[:4]]
    if not flat_recommendations:
        flat_recommendations.append(
            f"Campaign '{campaign}': {support_followup}."
        )

    return {
        "customer_segment": segment,
        "segment_description": segment_desc,
        "is_price_sensitive": is_price_sensitive,
        "price_sensitivity_reason": price_reason,
        "recommended_campaign": campaign,
        "suggested_contract_plan": suggested_contract,
        "suggested_service_packages": service_packages,
        "support_followup": support_followup,
        "rule_explanations": rule_explanations,
        "recommendations_list": flat_recommendations,
        "disclaimer": RETENTION_DISCLAIMER,
    }


def _ensure_lightgbm_dll_path() -> None:
    """Register scikit-learn's OpenMP DLL path so pickled LightGBM models load on Windows."""
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        sklearn_libs = Path(sklearn.__file__).resolve().parent / ".libs"
        if sklearn_libs.exists():
            os.add_dll_directory(str(sklearn_libs))


def _unwrap_estimator(model: Any) -> Any:
    """Return final estimator if wrapped inside an imblearn/sklearn Pipeline."""
    if hasattr(model, "steps"):
        return model.steps[-1][1]
    return model


def _build_shap_explainer(model: Any, background_X: Optional[pd.DataFrame] = None) -> Any:
    """Create the appropriate SHAP explainer for tree or linear estimators."""
    base_model = _unwrap_estimator(model)
    if isinstance(base_model, LogisticRegression):
        if background_X is None:
            train_path = PROCESSED_DIR / "X_train_prepared.csv"
            background_X = pd.read_csv(train_path).sample(
                n=min(200, 5634), random_state=42
            )
        return shap.LinearExplainer(base_model, background_X)
    return shap.TreeExplainer(base_model)


def _extract_positive_shap(explainer: Any, X: pd.DataFrame) -> np.ndarray:
    """Normalize SHAP output across tree/linear models into shape (n_samples, n_features) for class 1."""
    raw_shap = explainer.shap_values(X)
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1])
    arr = np.asarray(raw_shap)
    if arr.ndim == 3:
        if arr.shape[0] == 2 and arr.shape[1] == len(X):
            return arr[1]
        return arr[:, :, 1]
    return arr


def _build_plain_english_explanation(
    prob_pct: float,
    risk_tier: str,
    positive_factors: List[Dict[str, Any]],
    negative_factors: List[Dict[str, Any]],
) -> str:
    """Build a beginner-friendly summary explaining why churn probability is high or low."""
    pos_text = (
        ", ".join(f"{f['label']} ({f['customer_value']})" for f in positive_factors[:3])
        if positive_factors
        else "no strong churn-increasing risk factors"
    )
    neg_text = (
        ", ".join(f"{f['label']} ({f['customer_value']})" for f in negative_factors[:2])
        if negative_factors
        else "no strong protective factors"
    )
    if risk_tier == "High Risk":
        return (
            f"This customer has a HIGH churn probability ({prob_pct:.2f}%) primarily because of {pos_text}, "
            f"which strongly outweighs protective traits ({neg_text})."
        )
    if risk_tier == "Medium Risk":
        return (
            f"This customer is at MEDIUM churn risk ({prob_pct:.2f}%). Risk is pushed up by {pos_text}, "
            f"partially balanced by {neg_text}."
        )
    return (
        f"This customer has a LOW churn probability ({prob_pct:.2f}%), protected mainly by {neg_text}, "
        f"with only minor risk pressure from {pos_text}."
    )


def create_customer_shap_impact_figure(customer_report: Dict[str, Any]):
    """Build a diverging Plotly bar chart showing positive and negative SHAP impacts."""
    impacts = customer_report.get("all_factor_impacts", [])
    if not impacts:
        return None
    df_plot = pd.DataFrame(impacts).sort_values("shap_impact", ascending=True)
    df_plot["Direction"] = np.where(
        df_plot["shap_impact"] >= 0,
        "Increases Churn Risk (+)",
        "Reduces Churn Risk (-)",
    )
    fig = px.bar(
        df_plot,
        x="shap_impact",
        y="label",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Increases Churn Risk (+)": "#EF4444",
            "Reduces Churn Risk (-)": "#10B981",
        },
        text="customer_value",
        labels={"shap_impact": "SHAP Impact (log-odds)", "label": ""},
        title=f"Customer {customer_report['customerID']} — Positive & Negative Churn Drivers",
    )
    fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="#6B7280")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
    return fig


class ChurnRetentionEngine:
    """Reusable engine combining churn prediction, SHAP explainability, and retention actions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        preprocessor_path: Path = DEFAULT_PREPROCESSOR_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        seg_model_path: Path = DEFAULT_SEG_MODEL_PATH,
    ) -> None:
        _ensure_lightgbm_dll_path()
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.feature_names: List[str] = self.metadata["feature_names"]
        self.explainer = _build_shap_explainer(self.model)
        self.segmentation_engine: Optional[CustomerSegmentationEngine] = (
            CustomerSegmentationEngine(seg_model_path)
            if seg_model_path.exists()
            else None
        )

    def analyze_customers(
        self, customer_input: Union[Dict[str, Any], pd.Series, pd.DataFrame]
    ) -> List[Dict[str, Any]]:
        """Score one or more customers and return risk tier, SHAP drivers, segment, and retention plan."""
        if isinstance(customer_input, dict):
            raw_df = pd.DataFrame([customer_input])
        elif isinstance(customer_input, pd.Series):
            raw_df = customer_input.to_frame().T
        else:
            raw_df = customer_input.copy()

        engineered_df, X_prepared = prepare_features_for_inference(raw_df, self.preprocessor)
        probabilities = self.model.predict_proba(X_prepared)[:, 1]
        shap_matrix = _extract_positive_shap(self.explainer, X_prepared)
        seg_df = (
            self.segmentation_engine.predict_segments(engineered_df)
            if self.segmentation_engine is not None
            else None
        )

        results: List[Dict[str, Any]] = []
        for pos, (idx, row) in enumerate(engineered_df.iterrows()):
            prob = float(probabilities[pos])
            risk_tier = assign_risk_tier(prob)
            segment = (
                str(seg_df.iloc[pos]["segment"])
                if seg_df is not None
                else "Unassigned Segment"
            )
            segment_desc = (
                str(seg_df.iloc[pos]["segment_description"])
                if seg_df is not None
                else ""
            )

            # Aggregate additive SHAP contributions by original business feature
            grouped_shap: Dict[str, float] = {}
            for col_name, shap_val in zip(self.feature_names, shap_matrix[pos]):
                parent = _map_to_parent_feature(col_name)
                grouped_shap[parent] = grouped_shap.get(parent, 0.0) + float(shap_val)

            def _make_factor_entry(feat: str, val: float) -> Dict[str, Any]:
                friendly = FRIENDLY_FEATURE_NAMES.get(feat, feat)
                cust_val = _format_customer_feature_value(row, feat)
                sign = "+" if val >= 0 else ""
                return {
                    "feature": feat,
                    "label": friendly,
                    "customer_value": cust_val,
                    "shap_impact": round(val, 4),
                    "direction": "increases_risk" if val >= 0 else "reduces_risk",
                    "reason_text": f"{friendly} = {cust_val} (SHAP {sign}{val:.3f})",
                }

            positive_drivers = sorted(
                [(feat, val) for feat, val in grouped_shap.items() if val > 0.01],
                key=lambda x: x[1],
                reverse=True,
            )
            negative_drivers = sorted(
                [(feat, val) for feat, val in grouped_shap.items() if val < -0.01],
                key=lambda x: x[1],
            )
            strongest_all = sorted(
                [(feat, val) for feat, val in grouped_shap.items() if abs(val) > 0.01],
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:8]

            positive_factors = [_make_factor_entry(f, v) for f, v in positive_drivers[:4]]
            negative_factors = [_make_factor_entry(f, v) for f, v in negative_drivers[:4]]
            all_factor_impacts = [_make_factor_entry(f, v) for f, v in strongest_all]

            top_driver_keys = [r["feature"] for r in positive_factors]
            is_price_sensitive, price_reason = _detect_price_sensitivity(row, segment)
            retention_plan = _build_smart_retention_plan(
                row=row,
                risk_tier=risk_tier,
                segment=segment,
                segment_desc=segment_desc,
                is_price_sensitive=is_price_sensitive,
                price_reason=price_reason,
                top_driver_features=top_driver_keys,
            )
            summary_text = _build_plain_english_explanation(
                prob * 100.0, risk_tier, positive_factors, negative_factors
            )

            entry: Dict[str, Any] = {
                "customerID": str(row["customerID"]) if "customerID" in row else f"Row-{idx}",
                "churn_probability_pct": round(prob * 100.0, 2),
                "risk_tier": risk_tier,
                "customer_segment": segment,
                "segment_description": segment_desc,
                "is_price_sensitive": is_price_sensitive,
                "top_reasons": positive_factors,
                "positive_factors": positive_factors,
                "negative_factors": negative_factors,
                "all_factor_impacts": all_factor_impacts,
                "plain_english_summary": summary_text,
                "retention_plan": retention_plan,
                "retention_recommendations": retention_plan["recommendations_list"],
                "disclaimer": RETENTION_DISCLAIMER,
            }
            if "Churn" in row:
                entry["actual_churn"] = "Yes" if int(row["Churn"]) == 1 else "No"
            results.append(entry)

        return results


def compute_and_save_global_importance(
    save_path: Path = GLOBAL_IMPORTANCE_PATH,
) -> pd.DataFrame:
    """Compute global feature importance (Permutation ROC-AUC & Mean |SHAP|) on test set."""
    _ensure_lightgbm_dll_path()
    model = joblib.load(DEFAULT_MODEL_PATH)
    X_test = pd.read_csv(PROCESSED_DIR / "X_test_prepared.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["Churn"]

    perm = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42
    )
    explainer = _build_shap_explainer(model)
    shap_vals = _extract_positive_shap(explainer, X_test)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    importance_df = pd.DataFrame(
        {
            "encoded_feature": X_test.columns,
            "business_feature": [_map_to_parent_feature(c) for c in X_test.columns],
            "perm_importance_roc_auc": perm.importances_mean.round(5),
            "perm_importance_std": perm.importances_std.round(5),
            "mean_abs_shap": mean_abs_shap.round(5),
        }
    ).sort_values(by=["perm_importance_roc_auc", "mean_abs_shap"], ascending=False)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(save_path, index=False)
    return importance_df


def generate_shap_summary_plot(
    save_path: Path = SHAP_SUMMARY_PLOT_PATH,
    max_display: int = 15,
) -> Path:
    """Generate and save a global SHAP beeswarm summary plot on the held-out test set."""
    _ensure_lightgbm_dll_path()
    model = joblib.load(DEFAULT_MODEL_PATH)
    X_test = pd.read_csv(PROCESSED_DIR / "X_test_prepared.csv")
    explainer = _build_shap_explainer(model)
    shap_vals = _extract_positive_shap(explainer, X_test)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_test, max_display=max_display, show=False)
    plt.title("Global SHAP Summary Plot (Top 15 Churn Features)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


def save_sample_customer_impact_plot(
    customer_report: Dict[str, Any],
    save_path: Path = SAMPLE_IMPACT_PLOT_PATH,
) -> Path:
    """Save a static matplotlib diverging bar chart of positive/negative SHAP drivers."""
    impacts = customer_report.get("all_factor_impacts", [])
    df_plot = pd.DataFrame(impacts).sort_values("shap_impact", ascending=True)
    colors = ["#EF4444" if v >= 0 else "#10B981" for v in df_plot["shap_impact"]]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = [f"{r['label']} ({r['customer_value']})" for _, r in df_plot.iterrows()]
    ax.barh(labels, df_plot["shap_impact"], color=colors)
    ax.axvline(0, color="#374151", linestyle="--", linewidth=1)
    ax.set_xlabel("SHAP Impact on Churn Log-Odds (+ Increases Risk | - Protects)")
    ax.set_title(
        f"Customer {customer_report['customerID']} — {customer_report['churn_probability_pct']:.2f}% ({customer_report['risk_tier']})",
        fontweight="bold",
    )
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _select_diverse_test_samples(n_samples: int = 4) -> pd.DataFrame:
    """Select diverse test-set customers (High, Medium, Low risk) for demonstration."""
    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df = pd.read_csv(PROCESSED_DIR / "telco_churn_cleaned.csv")
    _, X_test, _, _, _ = prepare_train_test_splits(cleaned_df)

    # Align test indices back to untouched raw customer records
    raw_test = raw_df.loc[X_test.index].copy()
    engine = ChurnRetentionEngine()
    X_test_reset = X_test.reset_index(drop=True)
    probs = engine.model.predict_proba(X_test_reset)[:, 1]
    raw_test["pred_prob"] = probs

    high_sample = raw_test[(raw_test["pred_prob"] >= 0.78) & (raw_test["Churn"] == "Yes")].head(2)
    med_sample = raw_test[(raw_test["pred_prob"] >= 0.45) & (raw_test["pred_prob"] <= 0.58)].head(1)
    low_sample = raw_test[(raw_test["pred_prob"] <= 0.12) & (raw_test["Churn"] == "No")].head(1)

    selected = pd.concat([high_sample, med_sample, low_sample]).drop(columns=["pred_prob"])
    return selected.head(n_samples)


def run_phase5_demo() -> None:
    """Run global importance calculation and test the retention engine on sample customers."""
    engine = ChurnRetentionEngine()
    print(f"Loaded model: {engine.metadata['best_model_name']}")
    print(f"Loaded feature count: {len(engine.feature_names)}\n")

    global_imp = compute_and_save_global_importance()
    grouped_global = (
        global_imp.groupby("business_feature", as_index=False)[
            ["perm_importance_roc_auc", "mean_abs_shap"]
        ]
        .sum()
        .sort_values(by="mean_abs_shap", ascending=False)
    )
    grouped_global["friendly_name"] = grouped_global["business_feature"].map(
        lambda f: FRIENDLY_FEATURE_NAMES.get(f, f)
    )

    print("=== TOP 10 GLOBAL CHURN DRIVERS (Grouped by Business Feature) ===")
    print(
        grouped_global[
            ["business_feature", "friendly_name", "perm_importance_roc_auc", "mean_abs_shap"]
        ]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== TOP 10 ENCODED FEATURES (Permutation ROC-AUC Importance) ===")
    print(
        global_imp[["encoded_feature", "perm_importance_roc_auc", "mean_abs_shap"]]
        .head(10)
        .to_string(index=False)
    )

    samples = _select_diverse_test_samples(n_samples=4)
    reports = engine.analyze_customers(samples)
    summary_plot_path = generate_shap_summary_plot()
    sample_impact_path = save_sample_customer_impact_plot(reports[0])

    print(f"\nSaved global SHAP summary plot:  {summary_plot_path}")
    print(f"Saved sample feature impact plot: {sample_impact_path}")

    print("\n=== SAMPLE CUSTOMER SMART RETENTION & SHAP REPORTS ===")
    for i, rep in enumerate(reports, start=1):
        plan = rep["retention_plan"]
        print(f"\n--- Customer {i}: {rep['customerID']} (Actual Churn: {rep.get('actual_churn', 'N/A')}) ---")
        print(
            f"Churn Probability: {rep['churn_probability_pct']:.2f}% | Risk Tier: {rep['risk_tier']} "
            f"| Segment: {rep['customer_segment']} | Price-Sensitive: {rep['is_price_sensitive']}"
        )
        print(f"Explanation: {rep['plain_english_summary']}")
        print(f"Campaign: {plan['recommended_campaign']}")
        print(f"Suggested Contract Plan: {plan['suggested_contract_plan']}")
        print(f"Support Follow-Up: {plan['support_followup']}")
        print("Service Packages:")
        for pkg in plan["suggested_service_packages"]:
            print(f"  - {pkg}")
        print("Triggered Business Rules:")
        for rule in plan["rule_explanations"]:
            print(f"  * {rule}")
        print(f"({plan['disclaimer']})")


if __name__ == "__main__":
    run_phase5_demo()
