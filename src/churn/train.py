"""Train, compare and register the churn model.

  python -m churn.train            (run from src/, or with PYTHONPATH=src)

Every candidate is logged to MLflow (params, metrics, the model). The best one by validation PR-AUC is
kept, its decision threshold is chosen to maximise expected retention savings, and it ships only if the
test ROC-AUC passes MIN_TEST_ROC_AUC.
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import mlflow
import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import data
from .config import ARTIFACTS, META_PATH, MIN_TEST_ROC_AUC, MLFLOW_DB, MODEL_PATH, SEED, TARGET
from .model import best_threshold, candidates, expected_savings
from .monitor import reference


def metrics(y, p, t, monthly) -> dict:
    yhat = (p >= t).astype(int)
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc": round(average_precision_score(y, p), 4),
        "precision": round(precision_score(y, yhat, zero_division=0), 4),
        "recall": round(recall_score(y, yhat), 4),
        "f1": round(f1_score(y, yhat), 4),
        "expected_savings": round(expected_savings(y, p, t, monthly), 2),
    }


def main() -> int:
    t0 = time.time()
    df = data.load()
    X, y = df[data.feature_columns()], df[TARGET].to_numpy()
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment("telco-churn")
    results = {}
    for name, pipe in candidates().items():
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            p_val = pipe.predict_proba(X_val)[:, 1]
            thr, _ = best_threshold(y_val, p_val, X_val["MonthlyCharges"].to_numpy())
            m = metrics(y_val, p_val, thr, X_val["MonthlyCharges"].to_numpy())
            mlflow.log_params({"model": name, "threshold": thr, **{k: v for k, v in pipe.named_steps["model"].get_params().items()
                                                                    if isinstance(v, (int, float, str, bool))}})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            results[name] = (pipe, thr, m)
            print(f"{name:20s} val ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  recall {m['recall']:.2f}  savings {m['expected_savings']:,.0f}")

    best = max(results, key=lambda k: results[k][2]["pr_auc"])
    pipe, thr, val_m = results[best]
    p_test = pipe.predict_proba(X_test)[:, 1]
    test_m = metrics(y_test, p_test, thr, X_test["MonthlyCharges"].to_numpy())
    # baseline: contact nobody = 0; contact everyone:
    everyone = expected_savings(y_test, np.ones_like(p_test), 0.0, X_test["MonthlyCharges"].to_numpy())
    print(f"best: {best}  threshold {thr}  test {test_m}  (contact-everyone savings {everyone:,.0f})")

    with mlflow.start_run(run_name=f"{best}-final"):
        mlflow.log_params({"model": best, "threshold": thr})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})

    if test_m["roc_auc"] < MIN_TEST_ROC_AUC:
        print(f"QUALITY GATE FAILED: test ROC-AUC {test_m['roc_auc']} < {MIN_TEST_ROC_AUC}")
        return 1

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    META_PATH.write_text(json.dumps({
        "model": best, "threshold": thr, "validation": val_m, "test": test_m,
        "contact_everyone_savings_test": round(everyone, 2),
        "candidates": {k: v[2] for k, v in results.items()},
        "rows": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "churn_rate": round(float(y.mean()), 4),
        "sklearn": sklearn.__version__, "trained_seconds": round(time.time() - t0, 1),
        "reference": reference(X_train),
    }, indent=2))
    print(f"saved {MODEL_PATH.name} and {META_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
