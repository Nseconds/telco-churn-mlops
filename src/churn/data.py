"""Load, clean and validate the IBM Telco churn data (Apache-2.0, github.com/IBM/telco-customer-churn-on-icp4d)."""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from .config import CATEGORICAL, NUMERIC, RAW, TARGET

YES_NO = ["Yes", "No"]
SERVICE = ["Yes", "No", "No internet service"]

CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": YES_NO,
    "Dependents": YES_NO,
    "PhoneService": YES_NO,
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": SERVICE,
    "OnlineBackup": SERVICE,
    "DeviceProtection": SERVICE,
    "TechSupport": SERVICE,
    "StreamingTV": SERVICE,
    "StreamingMovies": SERVICE,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}

# Data-quality contract: training stops with a clear report if the data breaks it.
SCHEMA = pa.DataFrameSchema(
    {
        "tenure": pa.Column(int, pa.Check.in_range(0, 100)),
        "MonthlyCharges": pa.Column(float, pa.Check.in_range(0, 500)),
        "TotalCharges": pa.Column(float, pa.Check.ge(0)),
        "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1])),
        **{c: pa.Column(str, pa.Check.isin(v)) for c, v in CATEGORIES.items()},
        TARGET: pa.Column(int, pa.Check.isin([0, 1]), required=False),
    },
    checks=[pa.Check(lambda d: (d["TotalCharges"] >= d["MonthlyCharges"] * 0.5) | (d["tenure"] <= 1),
                     error="TotalCharges too low for tenure")],
    strict=False,
)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop(columns=[c for c in ["customerID"] if c in df])
    # TotalCharges is blank for brand-new customers (tenure 0): they have paid nothing yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", "0"), errors="coerce").fillna(0.0)
    df["tenure"] = df["tenure"].astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str)
    if TARGET in df and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    return SCHEMA.validate(df, lazy=True)


def load(path=RAW) -> pd.DataFrame:
    return validate(clean(pd.read_csv(path)))


def feature_columns() -> list[str]:
    return NUMERIC + CATEGORICAL
