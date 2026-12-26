"""Model zoo, cost-based threshold, per-customer explanations and retention advice."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import CATEGORICAL, CUSTOMER_VALUE, OFFER_COST, OFFER_SUCCESS, SEED
from .features import AddFeatures, preprocessor


def candidates() -> dict[str, Pipeline]:
    est = {
        "logistic_regression": LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "lightgbm": LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                   random_state=SEED, verbose=-1),
    }
    return {k: Pipeline([("features", AddFeatures()), ("prep", preprocessor()), ("model", m)]) for k, m in est.items()}


def expected_savings(y: np.ndarray, p: np.ndarray, threshold: float, monthly: np.ndarray) -> float:
    """Money kept by contacting everyone above the threshold: saved churners minus offer costs."""
    contact = p >= threshold
    saved = (contact & (y == 1)) * monthly * CUSTOMER_VALUE * OFFER_SUCCESS
    return float(saved.sum() - contact.sum() * OFFER_COST)


def best_threshold(y, p, monthly) -> tuple[float, float]:
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    scores = [expected_savings(y, p, t, monthly) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


def contributions(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Per-customer contribution of each ORIGINAL column to the churn score (log-odds), one-hot groups summed."""
    Z = pipe[:-1].transform(X)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    m = pipe.named_steps["model"]
    if isinstance(m, LGBMClassifier):
        c = m.predict(Z, pred_contrib=True)[:, :-1]  # native SHAP values, last column = bias
    elif isinstance(m, LogisticRegression):
        c = np.asarray(Z) * m.coef_[0]
    else:
        return pd.DataFrame(index=X.index)
    df = pd.DataFrame(c, columns=names, index=X.index)
    groups = {n: next((col for col in CATEGORICAL if n.startswith(col + "_")), n) for n in names}
    return df.T.groupby(groups).sum().T


ADVICE = {
    "Contract": "Offer a discounted one- or two-year contract.",
    "tenure": "New customer: assign onboarding support in the first months.",
    "is_new_customer": "New customer: assign onboarding support in the first months.",
    "InternetService": "Check fibre service quality and price for this area.",
    "PaymentMethod": "Suggest automatic payment (bank transfer or card) with a small credit.",
    "TechSupport": "Offer free tech support for three months.",
    "OnlineSecurity": "Bundle online security at no extra cost for a trial period.",
    "MonthlyCharges": "Review the plan: a cheaper bundle may fit their usage.",
    "avg_monthly_spend": "Review the plan: a cheaper bundle may fit their usage.",
    "PaperlessBilling": "Confirm billing is clear; send a simple monthly summary.",
}


def reasons_and_advice(contrib_row: pd.Series, k: int = 3) -> tuple[list[dict], list[str]]:
    top = contrib_row[contrib_row > 0].sort_values(ascending=False).head(k)
    reasons = [{"feature": f, "impact": round(float(v), 3)} for f, v in top.items()]
    advice = list(dict.fromkeys(ADVICE[f] for f in top.index if f in ADVICE))
    return reasons, advice
