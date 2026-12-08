r"""Integrated Streamlit Dashboard for Telecom Customer Churn Prevention & Retention Engine.

Combines all upgraded project modules cleanly across 5 tabs:
  1. Customer Predictor & Retention (Single Customer + Bulk CSV Upload, SHAP, Smart Rules)
  2. Business Impact & Analytics (Estimated Risk/Revenue vs. Actual Measured Results)
  3. Segmentation & Explainability (K-Means Personas, 2D PCA, Global SHAP Summary)
  4. Model Performance & Tuning (9-Model Comparison + Before/After Grid/Random Search)
  5. Monitoring & Retraining (Drift Detection, Version Registry, Controlled Retraining & Rollback)

Run from the project root directory using:
    .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import prepare_features_for_inference
from src.monitoring import (
    build_or_load_reference_baseline,
    detect_data_drift,
    evaluate_and_log_batch,
    get_version_comparison_df,
    load_monitoring_history,
    load_registry,
)
from src.retention_engine import (
    ChurnRetentionEngine,
    FRIENDLY_FEATURE_NAMES,
    RETENTION_DISCLAIMER,
    assign_risk_tier,
    create_customer_shap_impact_figure,
)
from src.retraining import (
    rollback_to_fallback,
    run_controlled_retraining,
    validate_uploaded_dataset,
)
from src.segmentation import CustomerSegmentationEngine
from src.train_models import ensure_lightgbm_dll_path

MODELS_DIR = PROJECT_ROOT / "models"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

PRESET_CUSTOMERS: Dict[str, Dict[str, Any]] = {
    "High-Risk Sample (New Fiber Month-to-Month)": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.70,
        "TotalCharges": 151.65,
    },
    "Medium-Risk Sample (18-Month Watchlist)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 18,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.50,
        "TotalCharges": 1611.00,
    },
    "Low-Risk Sample (Loyal 2-Year Customer)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "No",
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service",
        "TechSupport": "No internet service",
        "StreamingTV": "No internet service",
        "StreamingMovies": "No internet service",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 25.20,
        "TotalCharges": 1512.00,
    },
}


@st.cache_resource
def load_engine() -> ChurnRetentionEngine:
    """Load and cache the saved model, preprocessor, SHAP explainer, and segmentation engine."""
    return ChurnRetentionEngine()


@st.cache_data
def load_dashboard_artifacts() -> Dict[str, Any]:
    """Load saved comparison tables, metadata, feature importance, and segmentation summaries."""
    comparison_df = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    global_imp_df = pd.read_csv(MODELS_DIR / "global_feature_importance.csv")
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)

    tuning_path = MODELS_DIR / "tuning_comparison.csv"
    tuning_df = pd.read_csv(tuning_path) if tuning_path.exists() else pd.DataFrame()

    best_params_path = MODELS_DIR / "best_params.json"
    best_params = json.loads(best_params_path.read_text(encoding="utf-8")) if best_params_path.exists() else {}

    seg_summary_path = MODELS_DIR / "customer_segments_summary.csv"
    seg_summary_df = pd.read_csv(seg_summary_path) if seg_summary_path.exists() else pd.DataFrame()

    return {
        "comparison_df": comparison_df,
        "metadata": metadata,
        "global_imp_df": global_imp_df,
        "cleaned_df": cleaned_df,
        "tuning_df": tuning_df,
        "best_params": best_params,
        "seg_summary_df": seg_summary_df,
    }


@st.cache_data
def compute_portfolio_risk_snapshot() -> pd.DataFrame:
    """Score the cleaned customer portfolio once for Phase 8 executive business analytics."""
    ensure_lightgbm_dll_path()
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    model = joblib.load(MODELS_DIR / "best_churn_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    seg_engine = CustomerSegmentationEngine()

    _, X_prep = prepare_features_for_inference(cleaned_df, preprocessor)
    probs = model.predict_proba(X_prep)[:, 1]
    seg_df = seg_engine.predict_segments(cleaned_df)

    portfolio = cleaned_df[
        ["customerID", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn"]
    ].copy()
    portfolio["Churn_Prob"] = probs
    portfolio["Churn_Prob_Pct"] = np.round(probs * 100.0, 2)
    portfolio["Risk_Tier"] = [assign_risk_tier(float(p)) for p in probs]
    portfolio["Segment"] = seg_df["segment"].values
    portfolio["Expected_Monthly_Rev_At_Risk"] = np.round(
        portfolio["Churn_Prob"] * portfolio["MonthlyCharges"], 2
    )
    return portfolio


def _render_risk_badge(risk_tier: str, prob_pct: float, segment: str, price_sensitive: bool) -> None:
    """Display a color-coded risk badge including segment and price-sensitivity status."""
    styles = {
        "High Risk": ("#FEE2E2", "#991B1B", "#EF4444"),
        "Medium Risk": ("#FEF3C7", "#92400E", "#F59E0B"),
        "Low Risk": ("#DCFCE7", "#166534", "#22C55E"),
    }
    bg, text, border = styles.get(risk_tier, ("#E5E7EB", "#1F2937", "#9CA3AF"))
    price_tag = "Yes" if price_sensitive else "No"
    st.markdown(
        f"""
        <div style="
            background-color: {bg};
            color: {text};
            border-left: 6px solid {border};
            padding: 14px 18px;
            border-radius: 8px;
            font-size: 17px;
            font-weight: 700;
            margin-bottom: 12px;
        ">
            Risk Tier: {risk_tier} &nbsp;|&nbsp; Churn Probability: {prob_pct:.2f}%
            &nbsp;|&nbsp; Segment: {segment} &nbsp;|&nbsp; Price-Sensitive: {price_tag}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_customer_explanation_card(result: Dict[str, Any], chart_key: str) -> None:
    """Render full SHAP explanation (positive & negative) and Smart Retention Plan."""
    prob_pct = result["churn_probability_pct"]
    risk_tier = result["risk_tier"]
    segment = result.get("customer_segment", "Unassigned Segment")
    price_sensitive = bool(result.get("is_price_sensitive", False))

    _render_risk_badge(risk_tier, prob_pct, segment, price_sensitive)
    st.progress(min(max(prob_pct / 100.0, 0.0), 1.0))
    st.info(f"**Why this prediction:** {result.get('plain_english_summary', '')}")

    col_shap, col_plan = st.columns([1.15, 1.0])

    with col_shap:
        st.markdown("#### Positive & Negative SHAP Drivers")
        fig_shap = create_customer_shap_impact_figure(result)
        if fig_shap is not None:
            st.plotly_chart(fig_shap, width="stretch", key=chart_key)

        pos_factors = result.get("positive_factors", [])
        neg_factors = result.get("negative_factors", [])
        if pos_factors:
            st.markdown("**Factors Pushing Risk UP (+):**")
            for f in pos_factors:
                st.write(f"- :red[+] {f['reason_text']}")
        if neg_factors:
            st.markdown("**Protective Factors Pulling Risk DOWN (-):**")
            for f in neg_factors:
                st.write(f"- :green[-] {f['reason_text']}")

    with col_plan:
        st.markdown("#### Smart Retention Plan")
        plan = result.get("retention_plan", {})
        st.write(f"**Campaign:** `{plan.get('recommended_campaign', 'N/A')}`")
        st.write(f"**Suggested Contract Plan:** {plan.get('suggested_contract_plan', 'N/A')}")
        st.write(f"**Support Follow-Up:** {plan.get('support_followup', 'N/A')}")

        st.markdown("**Suggested Service Packages:**")
        for pkg in plan.get("suggested_service_packages", []):
            st.success(f"- {pkg}")

        with st.expander("Explainable Business Rules Triggered"):
            for rule in plan.get("rule_explanations", []):
                st.write(f"- {rule}")

        st.caption(plan.get("disclaimer", RETENTION_DISCLAIMER))


def _render_single_customer_mode(engine: ChurnRetentionEngine) -> None:
    """Render single-customer interactive prediction form and output."""
    preset_choice = st.selectbox(
        "Quick Sample Preset",
        options=list(PRESET_CUSTOMERS.keys()),
        index=0,
    )
    defaults = PRESET_CUSTOMERS[preset_choice]

    yes_no = ["No", "Yes"]
    contract_opts = ["Month-to-month", "One year", "Two year"]
    internet_opts = ["Fiber optic", "DSL", "No"]
    payment_opts = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    addon_opts = ["No", "Yes", "No internet service"]
    multiline_opts = ["No", "Yes", "No phone service"]

    with st.form("customer_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Customer Profile**")
            gender = st.selectbox(
                "Gender", ["Female", "Male"], index=["Female", "Male"].index(defaults["gender"])
            )
            senior_label = st.selectbox("Senior Citizen", yes_no, index=defaults["SeniorCitizen"])
            partner = st.selectbox("Has Partner", yes_no, index=yes_no.index(defaults["Partner"]))
            dependents = st.selectbox("Has Dependents", yes_no, index=yes_no.index(defaults["Dependents"]))
            tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=int(defaults["tenure"]))

        with col2:
            st.markdown("**Billing & Contract**")
            contract = st.selectbox("Contract Type", contract_opts, index=contract_opts.index(defaults["Contract"]))
            payment_method = st.selectbox(
                "Payment Method", payment_opts, index=payment_opts.index(defaults["PaymentMethod"])
            )
            paperless = st.selectbox(
                "Paperless Billing", yes_no, index=yes_no.index(defaults["PaperlessBilling"])
            )
            monthly_charges = st.slider(
                "Monthly Charges ($)",
                min_value=18.25,
                max_value=118.75,
                value=float(defaults["MonthlyCharges"]),
                step=0.25,
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=float(defaults["TotalCharges"]),
                step=10.0,
            )

        with col3:
            st.markdown("**Services & Add-Ons**")
            phone_service = st.selectbox("Phone Service", yes_no, index=yes_no.index(defaults["PhoneService"]))
            multiple_lines = st.selectbox(
                "Multiple Lines", multiline_opts, index=multiline_opts.index(defaults["MultipleLines"])
            )
            internet_service = st.selectbox(
                "Internet Service", internet_opts, index=internet_opts.index(defaults["InternetService"])
            )
            online_security = st.selectbox(
                "Online Security", addon_opts, index=addon_opts.index(defaults["OnlineSecurity"])
            )
            tech_support = st.selectbox(
                "Tech Support", addon_opts, index=addon_opts.index(defaults["TechSupport"])
            )

        with st.expander("Additional Add-On Services (Optional)", expanded=False):
            ec1, ec2, ec3, ec4 = st.columns(4)
            online_backup = ec1.selectbox(
                "Online Backup", addon_opts, index=addon_opts.index(defaults["OnlineBackup"])
            )
            device_protection = ec2.selectbox(
                "Device Protection", addon_opts, index=addon_opts.index(defaults["DeviceProtection"])
            )
            streaming_tv = ec3.selectbox(
                "Streaming TV", addon_opts, index=addon_opts.index(defaults["StreamingTV"])
            )
            streaming_movies = ec4.selectbox(
                "Streaming Movies", addon_opts, index=addon_opts.index(defaults["StreamingMovies"])
            )

        st.form_submit_button("Predict Churn Risk & Generate Retention Plan", type="primary")

    customer_payload = {
        "customerID": "LIVE-PREVIEW",
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": "No phone service" if phone_service == "No" else multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": "No internet service" if internet_service == "No" else online_security,
        "OnlineBackup": "No internet service" if internet_service == "No" else online_backup,
        "DeviceProtection": "No internet service" if internet_service == "No" else device_protection,
        "TechSupport": "No internet service" if internet_service == "No" else tech_support,
        "StreamingTV": "No internet service" if internet_service == "No" else streaming_tv,
        "StreamingMovies": "No internet service" if internet_service == "No" else streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": 0.0 if tenure == 0 else total_charges,
    }

    try:
        result = engine.analyze_customers(customer_payload)[0]
        st.divider()
        _render_customer_explanation_card(result, chart_key="single_shap_chart")
    except Exception as exc:
        st.error(f"Could not score customer profile: {exc}")


def _render_batch_prediction_mode(engine: ChurnRetentionEngine) -> None:
    """Render Phase 9 bulk CSV upload prediction, inspection, and CSV export."""
    st.markdown(
        "Upload a customer CSV containing the Telco schema columns (`gender`, `SeniorCitizen`, `Partner`, "
        "`Dependents`, `tenure`, `PhoneService`, ..., `MonthlyCharges`, `TotalCharges`; `Churn` is optional)."
    )

    sample_batch_df = pd.read_csv(RAW_DATA_PATH).drop(columns=["Churn"]).tail(25)
    c_dl, c_demo = st.columns([1, 1])
    c_dl.download_button(
        label="Download Sample Batch CSV Template (25 Customers)",
        data=sample_batch_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_customers_batch.csv",
        mime="text/csv",
    )
    use_demo_batch = c_demo.checkbox("Preview using built-in 25-customer sample batch", value=False)

    uploaded = st.file_uploader("Upload Customer Batch CSV", type=["csv"], key="batch_predict_upload")

    batch_df = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Unable to read uploaded CSV file: {exc}")
            return
    elif use_demo_batch:
        batch_df = sample_batch_df.copy()

    if batch_df is None:
        st.info("Upload a CSV file above or check the sample batch preview box to run bulk predictions.")
        return

    val = validate_uploaded_dataset(batch_df, require_target=False)
    if not val["is_valid"]:
        for err in val["errors"]:
            st.error(err)
        return
    for warn in val["warnings"]:
        st.warning(warn)

    max_rows = 1500
    if len(batch_df) > max_rows:
        st.warning(f"Large upload ({len(batch_df):,} rows). Scoring the first {max_rows:,} rows for interactive speed.")
        batch_df = batch_df.head(max_rows).copy()

    try:
        reports = engine.analyze_customers(batch_df)
    except Exception as exc:
        st.error(f"Batch prediction failed during preprocessing or scoring: {exc}")
        return

    summary_rows: List[Dict[str, Any]] = []
    for pos, rep in enumerate(reports):
        plan = rep["retention_plan"]
        top_reason = rep["positive_factors"][0]["reason_text"] if rep["positive_factors"] else "Protective profile"
        monthly_val = float(batch_df.iloc[pos]["MonthlyCharges"])
        summary_rows.append(
            {
                "customerID": rep["customerID"],
                "Churn_Probability_Pct": rep["churn_probability_pct"],
                "Risk_Tier": rep["risk_tier"],
                "Customer_Segment": rep["customer_segment"],
                "Price_Sensitive": rep["is_price_sensitive"],
                "MonthlyCharges": monthly_val,
                "Top_Risk_Driver": top_reason,
                "Recommended_Campaign": plan["recommended_campaign"],
                "Suggested_Contract": plan["suggested_contract_plan"],
                "Support_FollowUp": plan["support_followup"],
            }
        )

    out_df = pd.DataFrame(summary_rows).sort_values("Churn_Probability_Pct", ascending=False)
    high_df = out_df[out_df["Risk_Tier"] == "High Risk"]
    med_df = out_df[out_df["Risk_Tier"] == "Medium Risk"]
    low_df = out_df[out_df["Risk_Tier"] == "Low Risk"]

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Customers Scored", f"{len(out_df):,}")
    b2.metric("High Risk", f"{len(high_df):,}")
    b3.metric("Medium Risk", f"{len(med_df):,}")
    b4.metric("Low Risk", f"{len(low_df):,}")

    st.dataframe(out_df, width="stretch", hide_index=True)
    st.download_button(
        label="Download Batch Predictions & Retention Plans (CSV)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="batch_churn_retention_predictions.csv",
        mime="text/csv",
    )

    st.divider()
    st.markdown("#### Inspect Individual Customer from Batch")
    id_to_report = {r["customerID"]: r for r in reports}
    chosen_id = st.selectbox("Select Customer ID to Inspect", options=out_df["customerID"].tolist())
    if chosen_id in id_to_report:
        _render_customer_explanation_card(id_to_report[chosen_id], chart_key="batch_inspect_shap")


def render_predictor_tab(engine: ChurnRetentionEngine) -> None:
    """Render Tab 1: Single & Bulk Customer Churn Predictor + Retention Engine."""
    st.subheader("Live Customer Churn Predictor & Smart Retention Engine")
    mode = st.radio(
        "Prediction Mode",
        options=["Single Customer Prediction", "Bulk CSV Upload (Multiple Customers)"],
        horizontal=True,
    )
    if mode == "Single Customer Prediction":
        _render_single_customer_mode(engine)
    else:
        _render_batch_prediction_mode(engine)


def render_business_impact_tab(artifacts: Dict[str, Any]) -> None:
    """Render Tab 2 (Phase 8): Executive Business Impact & Analytics Dashboard."""
    st.subheader("Executive Business Impact & Retention Opportunity Analytics")
    st.caption(
        "Important Distinction: Metrics below explicitly separate **Actual Measured Results** "
        "(observed dataset churn & held-out test metrics) from **Estimated Business Impact** (model projections)."
    )

    portfolio = compute_portfolio_risk_snapshot()
    meta = artifacts["metadata"]
    best_m = meta["best_model_metrics"]

    # Section A: Actual Measured Results
    st.markdown("### 1. Actual Measured Results (Historical Dataset & Test Evaluation)")
    actual_churned = portfolio[portfolio["Churn"] == 1]
    actual_monthly_lost = float(actual_churned["MonthlyCharges"].sum())
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Observed Historical Churners", f"{len(actual_churned):,} ({portfolio['Churn'].mean()*100:.2f}%)")
    a2.metric("Actual Churned Monthly Billing", f"${actual_monthly_lost:,.2f}/mo")
    a3.metric("Measured Test Recall", f"{best_m['Recall']*100:.2f}%")
    a4.metric("Measured Test ROC-AUC", f"{best_m['ROC_AUC']:.4f}")

    st.divider()

    # Section B: Estimated Business Impact (Model Projections)
    st.markdown("### 2. Estimated Risk Portfolio & Revenue at Risk (Model Projections)")
    high_df = portfolio[portfolio["Risk_Tier"] == "High Risk"]
    med_df = portfolio[portfolio["Risk_Tier"] == "Medium Risk"]
    low_df = portfolio[portfolio["Risk_Tier"] == "Low Risk"]

    est_high_monthly_risk = float(high_df["MonthlyCharges"].sum())
    est_prob_weighted_monthly = float(portfolio["Expected_Monthly_Rev_At_Risk"].sum())

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Est. High-Risk Customers", f"{len(high_df):,}", f"{len(high_df)/len(portfolio)*100:.1f}% of base")
    e2.metric("Est. Medium-Risk Customers", f"{len(med_df):,}", f"{len(med_df)/len(portfolio)*100:.1f}% of base")
    e3.metric("Est. Low-Risk Customers", f"{len(low_df):,}", f"{len(low_df)/len(portfolio)*100:.1f}% of base")
    e4.metric("Est. Monthly Revenue at Risk (High Tier)", f"${est_high_monthly_risk:,.2f}/mo")

    st.info(
        f"**Probability-Weighted Expected Monthly Revenue at Risk (Estimated):** `${est_prob_weighted_monthly:,.2f}/month` "
        f"(~`${est_prob_weighted_monthly * 12:,.2f}/year` annualized across all `7,043` customers)."
    )

    save_rate_pct = st.slider(
        "Scenario Simulator — Assumed Retention Campaign Success Rate on High-Risk Customers (%)",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
    )
    est_saved_monthly = est_high_monthly_risk * (save_rate_pct / 100.0)
    s1, s2, s3 = st.columns(3)
    s1.metric("Est. High-Risk Customers Retained", f"~{int(round(len(high_df) * save_rate_pct / 100.0)):,}")
    s2.metric("Est. Monthly Revenue Opportunity", f"${est_saved_monthly:,.2f}/mo")
    s3.metric("Est. Annualized Retention Opportunity", f"${est_saved_monthly * 12:,.2f}/yr")
    st.caption(
        "Scenario Disclaimer: Revenue-saved figures are illustrative planning estimates based on assumed campaign "
        "response rates; ML predictions guide outreach and do not guarantee retention."
    )

    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        tier_counts = (
            portfolio["Risk_Tier"]
            .value_counts()
            .reindex(["High Risk", "Medium Risk", "Low Risk"])
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Customers"]
        fig_tiers = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Customers",
            color="Risk Tier",
            color_discrete_map={"High Risk": "#EF4444", "Medium Risk": "#F59E0B", "Low Risk": "#10B981"},
            text="Customers",
            title="Portfolio Risk Tier Counts (Model Estimated)",
        )
        fig_tiers.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_tiers, width="stretch")

    with c_right:
        seg_impact = (
            portfolio.groupby("Segment", as_index=False)
            .agg(
                Customers=("customerID", "count"),
                High_Risk_Count=("Risk_Tier", lambda s: int((s == "High Risk").sum())),
                Est_Expected_Monthly_Risk=("Expected_Monthly_Rev_At_Risk", "sum"),
                Actual_Churn_Pct=("Churn", lambda s: round(s.mean() * 100.0, 2)),
            )
            .sort_values("Est_Expected_Monthly_Risk", ascending=False)
        )
        fig_seg_rev = px.bar(
            seg_impact,
            x="Segment",
            y="Est_Expected_Monthly_Risk",
            color="Actual_Churn_Pct",
            color_continuous_scale="Reds",
            text_auto="$.2s",
            labels={"Est_Expected_Monthly_Risk": "Est. Monthly Risk ($)", "Actual_Churn_Pct": "Actual Churn %"},
            title="Estimated Monthly Revenue at Risk by Customer Segment",
        )
        fig_seg_rev.update_layout(height=360, xaxis_title="", margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_seg_rev, width="stretch")

    st.markdown("#### Segment Business Impact Breakdown")
    st.dataframe(seg_impact, width="stretch", hide_index=True)


def render_segmentation_shap_tab(artifacts: Dict[str, Any]) -> None:
    """Render Tab 3: Customer Segmentation (K-Means + PCA) & Global SHAP Explainability."""
    st.subheader("K-Means Customer Segmentation (Phase 4) & Global SHAP Explainability (Phase 3)")

    seg_summary_df: pd.DataFrame = artifacts["seg_summary_df"]
    global_imp_df: pd.DataFrame = artifacts["global_imp_df"]

    if not seg_summary_df.empty:
        st.markdown("### 1. K-Means Customer Segments (`k = 5`, Silhouette = `0.4429`)")
        st.dataframe(
            seg_summary_df[
                [
                    "segment",
                    "Customer_Count",
                    "Share_Pct",
                    "Avg_Tenure_Months",
                    "Avg_Monthly_Charges",
                    "Avg_Total_Charges",
                    "Month_to_Month_Pct",
                    "Actual_Churn_Rate_Pct",
                    "Description",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

        pca_img = MODELS_DIR / "kmeans_pca_clusters.png"
        k_eval_img = MODELS_DIR / "kmeans_elbow_silhouette.png"
        if pca_img.exists():
            st.image(str(pca_img), caption="2D PCA Projection (98.0% Variance): Customer Segments vs. Actual Churn")
        if k_eval_img.exists():
            with st.expander("View Elbow & Silhouette Evaluation Across k = 2..8"):
                st.image(str(k_eval_img), caption="K-Means Elbow Method & Silhouette Score (k = 2..8)")

    st.divider()
    st.markdown("### 2. Global SHAP Feature Importance & Summary Plot")
    col_shap_bar, col_shap_bee = st.columns([1.0, 1.1])

    with col_shap_bar:
        grouped_imp = (
            global_imp_df.groupby("business_feature", as_index=False)[["perm_importance_roc_auc", "mean_abs_shap"]]
            .sum()
            .sort_values("mean_abs_shap", ascending=False)
            .head(10)
        )
        grouped_imp["Friendly Feature"] = grouped_imp["business_feature"].map(
            lambda f: FRIENDLY_FEATURE_NAMES.get(f, f)
        )
        fig_imp = px.bar(
            grouped_imp.sort_values("mean_abs_shap", ascending=True),
            x="mean_abs_shap",
            y="Friendly Feature",
            orientation="h",
            color="perm_importance_roc_auc",
            color_continuous_scale="Blues",
            text_auto=".3f",
            labels={"mean_abs_shap": "Mean |SHAP| Impact", "perm_importance_roc_auc": "ROC-AUC Drop"},
            title="Top 10 Global Churn Drivers (Mean |SHAP|)",
        )
        fig_imp.update_layout(height=440, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_imp, width="stretch")

    with col_shap_bee:
        shap_bee_img = MODELS_DIR / "shap_summary_plot.png"
        if shap_bee_img.exists():
            st.image(
                str(shap_bee_img),
                caption="Global SHAP Beeswarm Plot (Red = High feature value, Blue = Low feature value)",
            )

    with st.expander("View All 44 Encoded Features (Permutation ROC-AUC & Mean |SHAP|)"):
        st.dataframe(global_imp_df, width="stretch", hide_index=True)


def render_models_tuning_tab(artifacts: Dict[str, Any]) -> None:
    """Render Tab 4: Multi-Algorithm Comparison & Hyperparameter Optimization Results."""
    comparison_df: pd.DataFrame = artifacts["comparison_df"]
    metadata: Dict[str, Any] = artifacts["metadata"]
    tuning_df: pd.DataFrame = artifacts["tuning_df"]
    best_params: Dict[str, Any] = artifacts["best_params"]

    st.subheader("Model Comparison (5-Fold Stratified CV & Held-Out Test Set)")
    st.write(f"**Active Champion Model:** `{metadata['best_model_name']}`")

    unavailable = metadata.get("unavailable_algorithms", {})
    if unavailable:
        for alg, reason in unavailable.items():
            st.warning(f"Note — `{alg}` was skipped on this environment: `{reason}`")

    st.dataframe(comparison_df, width="stretch", hide_index=True)

    ml_only = comparison_df[comparison_df["Model"] != "Dummy Baseline (Majority)"].melt(
        id_vars="Model",
        value_vars=["Recall", "F1_Score", "ROC_AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_models = px.bar(
        ml_only,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Held-Out Test Comparison: Recall, F1-Score & ROC-AUC",
        text_auto=".3f",
    )
    fig_models.update_layout(height=380, yaxis_range=[0, 1.0], xaxis_title="", margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig_models, width="stretch")

    if not tuning_df.empty:
        st.divider()
        st.subheader("Hyperparameter Optimization — Before vs. After (GridSearchCV & RandomizedSearchCV)")
        st.dataframe(tuning_df, width="stretch", hide_index=True)

        with st.expander("View Best Hyperparameters Found per Model"):
            for m_name, info in best_params.items():
                st.write(f"**{m_name}** (`{info['search_method']}` in `{info['search_time_s']}s`): `{info['best_params']}`")


def render_monitoring_retraining_tab() -> None:
    """Render Tab 5: Model Monitoring, Data Drift Detection & Controlled Retraining."""
    st.subheader("Model Version Registry, Data Drift Monitoring & Controlled Retraining")

    registry = load_registry()
    baseline = build_or_load_reference_baseline()

    r1, r2, r3 = st.columns(3)
    r1.metric("Active Model Version", registry["active_version"])
    r2.metric("Fallback Model Version", registry.get("fallback_version") or "None")
    r3.metric("Baseline Mean Pred Prob", f"{baseline['prediction_baseline']['mean_prob_pct']:.2f}%")

    st.markdown("#### 1. Model Version Comparison")
    st.dataframe(get_version_comparison_df(), width="stretch", hide_index=True)

    if registry.get("fallback_version"):
        if st.button(f"Rollback to Fallback Model ({registry['fallback_version']})"):
            rb = rollback_to_fallback()
            if rb["success"]:
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success(rb["message"])
                st.rerun()
            else:
                st.error(rb["message"])

    st.divider()
    st.markdown("#### 2. Data Drift & Prediction Distribution Monitor")
    drift_source = st.radio(
        "Select Batch to Monitor",
        options=["Held-Out Validation Slice", "Simulated Price/Contract Drift Demo", "Upload Custom Batch CSV"],
        horizontal=True,
    )

    monitor_df = None
    batch_label = "validation_slice"
    if drift_source == "Held-Out Validation Slice":
        monitor_df = pd.read_csv(RAW_DATA_PATH).tail(1409).copy()
        batch_label = "held_out_validation_slice"
    elif drift_source == "Simulated Price/Contract Drift Demo":
        monitor_df = pd.read_csv(RAW_DATA_PATH).tail(1409).copy()
        monitor_df["MonthlyCharges"] = (monitor_df["MonthlyCharges"] * 1.35).clip(upper=118.75)
        monitor_df["Contract"] = "Month-to-month"
        batch_label = "simulated_drift_demo"
    else:
        up_mon = st.file_uploader("Upload CSV for Drift & Prediction Monitoring", type=["csv"], key="mon_upload")
        if up_mon is not None:
            try:
                monitor_df = pd.read_csv(up_mon)
                batch_label = up_mon.name
            except Exception as exc:
                st.error(f"Could not read monitoring CSV: {exc}")

    if monitor_df is not None:
        val_m = validate_uploaded_dataset(monitor_df, require_target=False)
        if not val_m["is_valid"]:
            for err in val_m["errors"]:
                st.error(err)
        else:
            if st.button("Run Drift & Monitoring Check", type="primary"):
                res_mon = evaluate_and_log_batch(monitor_df, batch_name=batch_label, save_log=True)
                snap = res_mon["snapshot"]
                drift_tbl = res_mon["drift_table"]
                d_sum = snap["drift_summary"]
                p_dist = snap["prediction_distribution"]

                m1, m2, m3 = st.columns(3)
                m1.metric("Drift Status", d_sum["overall_status"])
                m2.metric("Max PSI", f"{d_sum['max_psi']:.4f}")
                m3.metric("Batch Mean Churn Prob", f"{p_dist['mean_prob_pct']:.2f}%")

                st.write(f"**Performance Status:** `{snap['performance_status']}`")
                if snap["performance_metrics"]:
                    st.json(snap["performance_metrics"])

                fig_psi = px.bar(
                    drift_tbl,
                    x="Feature",
                    y="PSI",
                    color="Drift_Status",
                    color_discrete_map={
                        "No Drift": "#10B981",
                        "Moderate Drift": "#F59E0B",
                        "Significant Drift": "#EF4444",
                    },
                    title="Feature Drift (Population Stability Index — PSI)",
                )
                fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#F59E0B")
                fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#EF4444")
                fig_psi.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
                st.plotly_chart(fig_psi, width="stretch")
                st.dataframe(drift_tbl, width="stretch", hide_index=True)

    history = load_monitoring_history()
    if history:
        with st.expander(f"Recent Logged Monitoring Snapshots ({len(history)})"):
            hist_rows = [
                {
                    "Timestamp": h["timestamp"],
                    "Batch": h["batch_name"],
                    "Version": h["active_version"],
                    "Customers": h["prediction_distribution"]["n_customers"],
                    "Mean_Prob_%": h["prediction_distribution"]["mean_prob_pct"],
                    "High_Risk_%": h["prediction_distribution"]["high_risk_pct"],
                    "Drift_Status": h["drift_summary"]["overall_status"],
                    "Max_PSI": h["drift_summary"]["max_psi"],
                }
                for h in reversed(history[-10:])
            ]
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 3. Controlled Automated Retraining Pipeline (Phase 7)")
    st.caption(
        "Upload a new labeled dataset (with `Churn` column). Retrained challengers deploy ONLY if they pass "
        "ROC-AUC >= 0.75, Recall >= 0.65, Overfit Gap <= 0.08, and match/beat the active champion; "
        "the previous model is archived as fallback."
    )

    retrain_file = st.file_uploader("Upload Labeled Training CSV (`Churn` required)", type=["csv"], key="retrain_upload")
    min_imp = st.number_input("Minimum Composite Improvement Required", min_value=0.0, max_value=0.20, value=0.0, step=0.005, format="%.3f")

    if retrain_file is not None:
        try:
            new_train_df = pd.read_csv(retrain_file)
        except Exception as exc:
            st.error(f"Could not read retraining CSV: {exc}")
            return

        val_r = validate_uploaded_dataset(new_train_df, require_target=True)
        if not val_r["is_valid"]:
            for err in val_r["errors"]:
                st.error(err)
        else:
            st.success(
                f"Schema Validated: {val_r['summary']['rows']:,} rows, "
                f"Churn distribution: {val_r['summary']['churn_distribution']}"
            )
            if st.button("Run Controlled Retraining & Evaluation Gate", type="primary"):
                with st.spinner("Training challengers via 5-fold CV and comparing against active champion..."):
                    res_rt = run_controlled_retraining(
                        new_train_df,
                        dataset_name=retrain_file.name,
                        min_improvement=float(min_imp),
                    )
                if res_rt["deployed"]:
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.success(res_rt["message"])
                else:
                    st.warning(res_rt["message"])
                st.json(res_rt["criteria_checks"])
                st.dataframe(res_rt["challengers_table"], width="stretch", hide_index=True)


def main() -> None:
    """Entry point for the integrated 5-tab Streamlit dashboard."""
    st.set_page_config(
        page_title="Telecom Churn Prevention & Retention Engine",
        page_icon="📡",
        layout="wide",
    )

    st.title("Telecom Customer Churn Prevention & Retention Engine")
    st.markdown(
        "End-to-end churn prediction, **SHAP explainability**, **K-Means segmentation**, "
        "**smart retention planning**, **drift monitoring**, and **controlled retraining**."
    )

    try:
        engine = load_engine()
        artifacts = load_dashboard_artifacts()
        registry = load_registry()
    except Exception as exc:
        st.error(
            "Startup Error: Could not load required model or dataset artifacts. "
            f"Ensure preprocessing and model training scripts have been run. Details: {exc}"
        )
        return

    best_metrics = artifacts["metadata"]["best_model_metrics"]
    cleaned_df = artifacts["cleaned_df"]
    st.caption(f"Active Model Registry Version: `{registry['active_version']}` — `{artifacts['metadata']['best_model_name']}`")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{len(cleaned_df):,}")
    k2.metric("Baseline Churn Rate", f"{cleaned_df['Churn'].mean() * 100:.2f}%")
    k3.metric("Best Model Recall (Test)", f"{best_metrics['Recall'] * 100:.2f}%")
    k4.metric("Best Model ROC-AUC (Test)", f"{best_metrics['ROC_AUC']:.4f}")

    tabs = st.tabs(
        [
            "Customer Predictor & Retention",
            "Business Impact & Analytics",
            "Segmentation & SHAP",
            "Model Performance & Tuning",
            "Monitoring & Retraining",
        ]
    )

    with tabs[0]:
        render_predictor_tab(engine)
    with tabs[1]:
        render_business_impact_tab(artifacts)
    with tabs[2]:
        render_segmentation_shap_tab(artifacts)
    with tabs[3]:
        render_models_tuning_tab(artifacts)
    with tabs[4]:
        render_monitoring_retraining_tab()


if __name__ == "__main__":
    main()
