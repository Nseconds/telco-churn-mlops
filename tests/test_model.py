import json

import numpy as np

from churn import config
from churn.model import best_threshold, expected_savings
from churn.monitor import drift, reference
from churn import data


def test_shipped_model_passes_quality_gate():
    meta = json.loads(config.META_PATH.read_text())
    assert meta["test"]["roc_auc"] >= config.MIN_TEST_ROC_AUC
    assert meta["test"]["expected_savings"] > meta["contact_everyone_savings_test"]


def test_threshold_maximises_savings():
    y = np.array([1, 0, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    m = np.full(6, 80.0)
    t, s = best_threshold(y, p, m)
    assert s == max(expected_savings(y, p, x, m) for x in np.arange(0.05, 0.95, 0.01))


def test_drift_detects_shift():
    df = data.load()[data.feature_columns()]
    ref = reference(df)
    assert not drift(df.sample(1000, random_state=0), ref)["retrain_recommended"]
    shifted = df.sample(1000, random_state=0).assign(MonthlyCharges=lambda d: d["MonthlyCharges"] * 1.8)
    out = drift(shifted, ref)
    assert out["features"]["MonthlyCharges"]["status"] == "large" and out["retrain_recommended"]
