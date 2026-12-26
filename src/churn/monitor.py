"""Data drift: Population Stability Index (PSI) of each input against the training data.
PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift (retrain)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORICAL, NUMERIC

EPS = 1e-4


def reference(df: pd.DataFrame) -> dict:
    ref = {}
    for c in NUMERIC:
        edges = np.unique(np.quantile(df[c], np.linspace(0, 1, 11)))
        counts, _ = np.histogram(df[c], bins=edges)
        ref[c] = {"edges": edges.tolist(), "share": (counts / counts.sum()).tolist()}
    for c in CATEGORICAL:
        ref[c] = {"share": df[c].value_counts(normalize=True).to_dict()}
    return ref


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift(batch: pd.DataFrame, ref: dict) -> dict:
    out = {}
    for c, r in ref.items():
        if c not in batch:
            continue
        if "edges" in r:
            edges = np.array(r["edges"], dtype=float)
            edges[0], edges[-1] = -np.inf, np.inf
            counts, _ = np.histogram(batch[c].astype(float), bins=edges)
            actual = counts / max(counts.sum(), 1)
            psi = _psi(np.array(r["share"]), actual)
        else:
            cats = list(r["share"])
            vc = batch[c].astype(str).value_counts(normalize=True)
            psi = _psi(np.array([r["share"][k] for k in cats]), np.array([vc.get(k, 0.0) for k in cats]))
        out[c] = {"psi": round(psi, 4), "status": "stable" if psi < 0.1 else "moderate" if psi < 0.25 else "large"}
    worst = max((v["psi"] for v in out.values()), default=0.0)
    return {"features": out, "max_psi": round(worst, 4), "retrain_recommended": worst >= 0.25}
