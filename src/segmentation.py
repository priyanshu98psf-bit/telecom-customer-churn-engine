"""Customer Segmentation using K-Means Clustering & PCA (Upgrade Phase 4).

Clusters customers strictly on observable behavioral and value features
(``tenure``, ``MonthlyCharges``, ``TotalCharges``) without using the target
``Churn`` label. Evaluates k=2..8 with Silhouette Score & Inertia, fits the
5-segment K-Means model on standardized training customers, profiles every
cluster into 5 actionable personas:
  - High-Value Customers
  - High-Risk Customers
  - Loyal Customers
  - New Customers
  - Price-Sensitive Customers

Saves the fitted segmentation pipeline, evaluation metrics, summary table, and
PCA + Elbow/Silhouette visualizations to ``models/``.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"

SEGMENTATION_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
DEFAULT_SEG_MODEL_PATH = MODELS_DIR / "segmentation_pipeline.joblib"
SEGMENT_SUMMARY_PATH = MODELS_DIR / "customer_segments_summary.csv"
K_EVAL_PATH = MODELS_DIR / "kmeans_k_evaluation.csv"
K_EVAL_PLOT_PATH = MODELS_DIR / "kmeans_elbow_silhouette.png"
PCA_PLOT_PATH = MODELS_DIR / "kmeans_pca_clusters.png"

SEGMENT_DESCRIPTIONS = {
    "High-Value Customers": "Long-tenure, top cumulative spenders with high monthly value and rich add-on adoption.",
    "High-Risk Customers": "Early-tenure customers paying high monthly bills, heavily concentrated on month-to-month contracts.",
    "Loyal Customers": "Long-tenured, low-bill customers with strong contract stability and minimal churn.",
    "New Customers": "Recently onboarded, low-bill entry customers still establishing service habits.",
    "Price-Sensitive Customers": "Established mid-to-long tenure customers paying elevated monthly rates with moderate contract flexibility.",
}


def evaluate_k_range(
    X_scaled: np.ndarray, k_min: int = 2, k_max: int = 8
) -> pd.DataFrame:
    """Evaluate K-Means clustering across k=k_min..k_max using Silhouette & Inertia."""
    rows: List[Dict[str, Any]] = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=min(3000, len(X_scaled)), random_state=42)
        rows.append(
            {
                "k": k,
                "silhouette_score": round(float(sil), 4),
                "inertia": round(float(km.inertia_), 2),
                "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
                "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            }
        )
    return pd.DataFrame(rows)


def _assign_segment_personas(centroids_df: pd.DataFrame) -> Dict[int, str]:
    """Deterministically map 5 K-Means cluster IDs to business personas from centroids."""
    remaining = centroids_df.copy()
    mapping: Dict[int, str] = {}

    # 1. High-Value: highest cumulative TotalCharges
    hv_id = int(remaining["TotalCharges"].idxmax())
    mapping[hv_id] = "High-Value Customers"
    remaining = remaining.drop(index=hv_id)

    # 2. Loyal: longest remaining tenure with lower MonthlyCharges (or longest tenure among low-charge clusters)
    loyal_candidates = remaining[remaining["MonthlyCharges"] < remaining["MonthlyCharges"].median()]
    loyal_id = int(loyal_candidates["tenure"].idxmax()) if not loyal_candidates.empty else int(remaining["tenure"].idxmax())
    mapping[loyal_id] = "Loyal Customers"
    remaining = remaining.drop(index=loyal_id)

    # 3. New: lowest TotalCharges & lowest MonthlyCharges among remaining
    new_id = int(remaining["MonthlyCharges"].idxmin())
    mapping[new_id] = "New Customers"
    remaining = remaining.drop(index=new_id)

    # 4 & 5: High-Risk vs Price-Sensitive (both pay high MonthlyCharges; High-Risk has shorter tenure)
    hr_id = int(remaining["tenure"].idxmin())
    mapping[hr_id] = "High-Risk Customers"
    remaining = remaining.drop(index=hr_id)

    ps_id = int(remaining.index[0])
    mapping[ps_id] = "Price-Sensitive Customers"
    return mapping


def _save_k_evaluation_plot(k_eval_df: pd.DataFrame, save_path: Path = K_EVAL_PLOT_PATH) -> None:
    """Plot Inertia (Elbow) and Silhouette Score across k values."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(k_eval_df["k"], k_eval_df["inertia"], marker="o", linewidth=2, color="#2563EB")
    axes[0].axvline(5, color="#EF4444", linestyle="--", alpha=0.7, label="Selected k=5")
    axes[0].set_title("Elbow Method (Inertia vs. k)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()

    axes[1].plot(k_eval_df["k"], k_eval_df["silhouette_score"], marker="s", linewidth=2, color="#10B981")
    axes[1].axvline(5, color="#EF4444", linestyle="--", alpha=0.7, label="Selected k=5")
    axes[1].set_title("Silhouette Score vs. k", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_pca_cluster_plot(
    pca_coords: np.ndarray,
    segment_labels: pd.Series,
    churn_labels: pd.Series,
    explained_var: np.ndarray,
    save_path: Path = PCA_PLOT_PATH,
) -> None:
    """Create side-by-side 2D PCA scatterplots colored by Customer Segment and Churn."""
    plot_df = pd.DataFrame(
        {
            "PC1": pca_coords[:, 0],
            "PC2": pca_coords[:, 1],
            "Segment": segment_labels.values,
            "Churn": np.where(churn_labels.values == 1, "Churned (Yes)", "Stayed (No)"),
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Segment",
        palette="Set2",
        alpha=0.65,
        s=28,
        ax=axes[0],
    )
    axes[0].set_title("2D PCA Projection Colored by K-Means Segment", fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% variance)")
    axes[0].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% variance)")
    axes[0].legend(title="Customer Segment", fontsize=8, loc="best")

    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Churn",
        palette={"Stayed (No)": "#2E86AB", "Churned (Yes)": "#E74C3C"},
        alpha=0.55,
        s=28,
        ax=axes[1],
    )
    axes[1].set_title("2D PCA Projection Colored by Actual Churn", fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({explained_var[0]*100:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({explained_var[1]*100:.1f}% variance)")
    axes[1].legend(title="Churn Outcome", fontsize=9, loc="best")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


class CustomerSegmentationEngine:
    """Reusable engine for assigning customers to K-Means segments and PCA coordinates."""

    def __init__(self, bundle_path: Path = DEFAULT_SEG_MODEL_PATH) -> None:
        bundle = joblib.load(bundle_path)
        self.scaler: StandardScaler = bundle["scaler"]
        self.kmeans: KMeans = bundle["kmeans"]
        self.pca: PCA = bundle["pca"]
        self.cluster_to_segment: Dict[int, str] = bundle["cluster_to_segment"]
        self.feature_cols: List[str] = bundle["feature_cols"]
        self.metrics: Dict[str, Any] = bundle["metrics"]

    def predict_segments(
        self, customer_input: Union[Dict[str, Any], pd.DataFrame]
    ) -> pd.DataFrame:
        """Assign cluster ID, business segment name, description, and PCA coordinates."""
        if isinstance(customer_input, dict):
            df = pd.DataFrame([customer_input])
        else:
            df = customer_input.copy()

        # Ensure TotalCharges is numeric for new/live rows (tenure == 0 -> 0.0)
        tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = np.where(
            tc.isna(),
            np.where(df["tenure"] == 0, 0.0, df["tenure"] * df["MonthlyCharges"]),
            tc,
        ).astype(float)

        X_scaled = self.scaler.transform(df[self.feature_cols])
        cluster_ids = self.kmeans.predict(X_scaled)
        pca_coords = self.pca.transform(X_scaled)

        segments = [self.cluster_to_segment[int(c)] for c in cluster_ids]
        return pd.DataFrame(
            {
                "cluster_id": cluster_ids,
                "segment": segments,
                "segment_description": [SEGMENT_DESCRIPTIONS[s] for s in segments],
                "pca_1": np.round(pca_coords[:, 0], 4),
                "pca_2": np.round(pca_coords[:, 1], 4),
            },
            index=df.index,
        )


def run_segmentation_pipeline() -> None:
    """Fit K-Means segmentation cleanly, evaluate quality, generate plots, and save artifacts."""
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)
    train_df, test_df = train_test_split(
        cleaned_df, test_size=0.20, random_state=42, stratify=cleaned_df["Churn"]
    )

    # Fit scaler, K-Means, and PCA on training split to avoid leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[SEGMENTATION_FEATURES])
    X_all_scaled = scaler.transform(cleaned_df[SEGMENTATION_FEATURES])

    k_eval_df = evaluate_k_range(X_train_scaled, k_min=2, k_max=8)

    kmeans = KMeans(n_clusters=5, n_init=20, random_state=42)
    train_clusters = kmeans.fit_predict(X_train_scaled)
    all_clusters = kmeans.predict(X_all_scaled)

    train_sil = float(silhouette_score(X_train_scaled, train_clusters))
    all_sil = float(silhouette_score(X_all_scaled, all_clusters))
    all_ch = float(calinski_harabasz_score(X_all_scaled, all_clusters))
    all_db = float(davies_bouldin_score(X_all_scaled, all_clusters))

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_train_scaled)
    pca_all = pca.transform(X_all_scaled)

    # Name clusters cleanly from training centroids
    train_centroids = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=SEGMENTATION_FEATURES,
    )
    cluster_to_segment = _assign_segment_personas(train_centroids)

    segmented_df = cleaned_df.copy()
    segmented_df["cluster_id"] = all_clusters
    segmented_df["segment"] = segmented_df["cluster_id"].map(cluster_to_segment)

    summary_df = (
        segmented_df.groupby(["cluster_id", "segment"], as_index=False)
        .agg(
            Customer_Count=("customerID", "count"),
            Share_Pct=("customerID", lambda s: round(len(s) / len(segmented_df) * 100.0, 2)),
            Avg_Tenure_Months=("tenure", lambda s: round(s.mean(), 1)),
            Avg_Monthly_Charges=("MonthlyCharges", lambda s: round(s.mean(), 2)),
            Avg_Total_Charges=("TotalCharges", lambda s: round(s.mean(), 2)),
            Avg_AddOn_Services=("num_add_on_services", lambda s: round(s.mean(), 2)),
            Month_to_Month_Pct=("Contract", lambda s: round((s == "Month-to-month").mean() * 100.0, 1)),
            AutoPay_Pct=("is_auto_pay", lambda s: round(s.mean() * 100.0, 1)),
            Actual_Churn_Rate_Pct=("Churn", lambda s: round(s.mean() * 100.0, 2)),
        )
        .sort_values(by="Actual_Churn_Rate_Pct", ascending=False)
    )
    summary_df["Description"] = summary_df["segment"].map(SEGMENT_DESCRIPTIONS)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "cluster_to_segment": cluster_to_segment,
        "feature_cols": SEGMENTATION_FEATURES,
        "metrics": {
            "n_clusters": 5,
            "train_silhouette_score": round(train_sil, 4),
            "full_silhouette_score": round(all_sil, 4),
            "calinski_harabasz_score": round(all_ch, 2),
            "davies_bouldin_score": round(all_db, 4),
            "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        },
    }
    joblib.dump(bundle, DEFAULT_SEG_MODEL_PATH)
    summary_df.to_csv(SEGMENT_SUMMARY_PATH, index=False)
    k_eval_df.to_csv(K_EVAL_PATH, index=False)
    _save_k_evaluation_plot(k_eval_df, K_EVAL_PLOT_PATH)
    _save_pca_cluster_plot(
        pca_all,
        segmented_df["segment"],
        segmented_df["Churn"],
        pca.explained_variance_ratio_,
        PCA_PLOT_PATH,
    )

    print("=== K-MEANS EVALUATION (k=2..8 on Training Split) ===")
    print(k_eval_df.to_string(index=False))

    print(
        f"\nSelected k=5 | Train Silhouette={train_sil:.4f} | Full Silhouette={all_sil:.4f} "
        f"| Calinski-Harabasz={all_ch:.1f} | Davies-Bouldin={all_db:.4f}"
    )
    print(f"PCA 2D Explained Variance: {pca.explained_variance_ratio_[0]*100:.1f}% + {pca.explained_variance_ratio_[1]*100:.1f}% = {sum(pca.explained_variance_ratio_)*100:.1f}%")

    print("\n=== CUSTOMER SEGMENTATION SUMMARY (All 7,043 Customers) ===")
    print(
        summary_df[
            [
                "segment",
                "Customer_Count",
                "Share_Pct",
                "Avg_Tenure_Months",
                "Avg_Monthly_Charges",
                "Avg_Total_Charges",
                "Month_to_Month_Pct",
                "Actual_Churn_Rate_Pct",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved segmentation pipeline: {DEFAULT_SEG_MODEL_PATH}")
    print(f"Saved segment summary:       {SEGMENT_SUMMARY_PATH}")
    print(f"Saved PCA plot:              {PCA_PLOT_PATH}")
    print(f"Saved Elbow/Silhouette plot: {K_EVAL_PLOT_PATH}")


if __name__ == "__main__":
    run_segmentation_pipeline()
