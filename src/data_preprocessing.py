"""Data cleaning, feature engineering, encoding, and scaling for Phase 3.

This module reads the untouched raw IBM Telco Customer Churn dataset from
``data/raw/Telco-Customer-Churn.csv`` and produces:
1. A cleaned, human-readable dataset with engineered domain features:
   ``data/processed/telco_churn_cleaned.csv``
2. Stratified, leakage-free encoded & scaled train/test datasets:
   ``data/processed/X_train_prepared.csv``, ``X_test_prepared.csv``,
   ``y_train.csv``, and ``y_test.csv``.

No ML model is trained in this module.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

RAW_DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
PROCESSED_DIR = Path("data/processed")

BINARY_YES_NO_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

ADD_ON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ORDINAL_COLS = ["Contract"]
CONTRACT_ORDER = [["Month-to-month", "One year", "Two year"]]

NOMINAL_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "charge_diff",
    "num_add_on_services",
]

PASSTHROUGH_BINARY_COLS = [
    "SeniorCitizen",
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "is_new_customer",
    "has_security_or_support",
    "is_auto_pay",
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the untouched raw CSV file and verify expected schema checks."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    df = pd.read_csv(path)
    if df.duplicated().sum() != 0:
        raise ValueError("Unexpected duplicate rows detected in raw dataset.")
    if df["customerID"].duplicated().sum() != 0:
        raise ValueError("Unexpected duplicate customerIDs detected in raw dataset.")
    return df


def clean_and_engineer_features(
    raw_df: pd.DataFrame, strict_total_charges: bool = True
) -> pd.DataFrame:
    """Clean TotalCharges, encode target & binary flags, and engineer domain features.

    All operations here are strictly row-wise so they introduce zero data leakage.
    """
    df = raw_df.copy()

    # 1. Handle hidden blank strings in TotalCharges (11 rows where tenure == 0)
    numeric_total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    new_customer_mask = df["tenure"] == 0
    if strict_total_charges and not (numeric_total.isna() == new_customer_mask).all():
        raise ValueError(
            "Found unexpected non-numeric TotalCharges rows where tenure != 0."
        )
    fallback_total = np.where(new_customer_mask, 0.0, df["tenure"] * df["MonthlyCharges"])
    df["TotalCharges"] = np.where(numeric_total.isna(), fallback_total, numeric_total).astype(float)

    # 2. Domain-driven row-level feature engineering
    df["is_new_customer"] = new_customer_mask.astype(int)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    ).round(4)
    df["charge_diff"] = (df["MonthlyCharges"] - df["avg_monthly_spend"]).round(4)
    df["num_add_on_services"] = (df[ADD_ON_SERVICE_COLS] == "Yes").sum(axis=1)
    df["has_security_or_support"] = (
        (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
    ).astype(int)
    df["is_auto_pay"] = (
        df["PaymentMethod"].str.contains("(automatic)", regex=False).astype(int)
    )

    # 3. Clean target encoding (No -> 0, Yes -> 1) when Churn column is present
    if "Churn" in df.columns:
        if pd.api.types.is_object_dtype(df["Churn"]) or pd.api.types.is_string_dtype(df["Churn"]):
            df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
        else:
            df["Churn"] = df["Churn"].astype(int)
    return df


def prepare_features_for_inference(
    customer_df: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Transform raw or cleaned customer records into prepared model features."""
    engineered_df = clean_and_engineer_features(customer_df, strict_total_charges=False)
    drop_cols = [c for c in ("customerID", "Churn") if c in engineered_df.columns]
    model_ready = encode_binary_columns(engineered_df.drop(columns=drop_cols))
    X_arr = preprocessor.transform(model_ready)
    feature_names = preprocessor.get_feature_names_out().tolist()
    X_prepared = pd.DataFrame(X_arr, columns=feature_names, index=engineered_df.index)
    return engineered_df, X_prepared


def encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map deterministic 2-category text columns to 0/1 integers."""
    encoded = df.copy()
    for col in BINARY_YES_NO_COLS:
        encoded[col] = encoded[col].map({"No": 0, "Yes": 1}).astype(int)
    encoded["gender"] = encoded["gender"].map({"Female": 0, "Male": 1}).astype(int)
    return encoded


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for scaling numeric features and encoding categories."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("ord", OrdinalEncoder(categories=CONTRACT_ORDER), ORDINAL_COLS),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                NOMINAL_COLS,
            ),
            ("bin", "passthrough", PASSTHROUGH_BINARY_COLS),
        ],
        verbose_feature_names_out=False,
    )


def prepare_train_test_splits(
    cleaned_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """Split data first to avoid leakage, then fit preprocessing only on X_train."""
    model_df = encode_binary_columns(cleaned_df.drop(columns=["customerID"]))
    X = model_df.drop(columns=["Churn"])
    y = model_df["Churn"]

    # Strict featurization ordering: split BEFORE fitting encoders or scalers
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    X_train_arr = preprocessor.fit_transform(X_train_raw)
    X_test_arr = preprocessor.transform(X_test_raw)

    feature_names = preprocessor.get_feature_names_out().tolist()
    X_train_prepared = pd.DataFrame(
        X_train_arr, columns=feature_names, index=X_train_raw.index
    )
    X_test_prepared = pd.DataFrame(
        X_test_arr, columns=feature_names, index=X_test_raw.index
    )
    return X_train_prepared, X_test_prepared, y_train, y_test, preprocessor


def run_preprocessing_pipeline() -> None:
    """Execute Phase 3 preprocessing end-to-end and save processed CSV files."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(RAW_DATA_PATH)
    cleaned_df = clean_and_engineer_features(raw_df)

    cleaned_path = PROCESSED_DIR / "telco_churn_cleaned.csv"
    cleaned_df.to_csv(cleaned_path, index=False)

    X_train, X_test, y_train, y_test, _ = prepare_train_test_splits(cleaned_df)
    X_train.to_csv(PROCESSED_DIR / "X_train_prepared.csv", index=False)
    X_test.to_csv(PROCESSED_DIR / "X_test_prepared.csv", index=False)
    y_train.to_frame(name="Churn").to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.to_frame(name="Churn").to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    print(f"Saved cleaned dataset: {cleaned_path} -> shape={cleaned_df.shape}")
    print(f"Saved X_train_prepared: shape={X_train.shape}, nulls={X_train.isna().sum().sum()}")
    print(f"Saved X_test_prepared:  shape={X_test.shape}, nulls={X_test.isna().sum().sum()}")
    print(f"Train Churn rate: {y_train.mean() * 100:.2f}% | Test Churn rate: {y_test.mean() * 100:.2f}%")
    print(f"Prepared feature count: {X_train.shape[1]}")
    print("Prepared features:", X_train.columns.tolist())


if __name__ == "__main__":
    run_preprocessing_pipeline()
