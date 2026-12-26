"""Feature engineering + preprocessing, in one sklearn pipeline so training and serving can't drift apart."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL, ENGINEERED, NUMERIC

SERVICES = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


class AddFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["avg_monthly_spend"] = X["TotalCharges"] / np.maximum(X["tenure"], 1)
        X["n_services"] = sum((X[c] == "Yes").astype(int) for c in SERVICES) + (X["InternetService"] != "No").astype(int)
        X["is_new_customer"] = (X["tenure"] <= 6).astype(int)
        return X


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC + ENGINEERED),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
