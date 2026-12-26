"""FastAPI serving layer for the churn model.

GET  /             small web page to try one customer
GET  /health       liveness
GET  /model-info   model name, threshold, test metrics, business assumptions
POST /predict      one customer -> churn probability, risk band, top reasons, retention advice
POST /predict/batch  up to 1,000 customers -> predictions + who to contact first
POST /drift        a batch of recent customers -> PSI drift per feature vs training data
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import config
from .data import clean, feature_columns, validate
from .model import contributions, reasons_and_advice
from .monitor import drift

YN = Literal["Yes", "No"]
SVC = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: YN = "No"
    Dependents: YN = "No"
    tenure: int = Field(..., ge=0, le=100, examples=[2])
    PhoneService: YN = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: SVC = "No"
    OnlineBackup: SVC = "No"
    DeviceProtection: SVC = "No"
    TechSupport: SVC = "No"
    StreamingTV: SVC = "No"
    StreamingMovies: SVC = "No"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: YN = "Yes"
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"
    MonthlyCharges: float = Field(..., ge=0, le=500, examples=[85.5])
    TotalCharges: float | None = Field(None, ge=0, description="Defaults to tenure x MonthlyCharges")


class Batch(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


app = FastAPI(title="Telco Churn API", version="1.0.0",
              description="Predicts which customers will leave, why, and what to offer them.")


@lru_cache
def load_model():
    if not config.MODEL_PATH.exists():
        raise RuntimeError("No model yet: run `python -m churn.train`.")
    return joblib.load(config.MODEL_PATH), json.loads(config.META_PATH.read_text())


def to_frame(rows: list[Customer]) -> pd.DataFrame:
    recs = []
    for c in rows:
        d = c.model_dump()
        if d["TotalCharges"] is None:
            d["TotalCharges"] = round(d["tenure"] * d["MonthlyCharges"], 2)
        recs.append(d)
    return validate(clean(pd.DataFrame(recs)))[feature_columns()]


def band(p: float, t: float) -> str:
    return "high" if p >= max(t, 0.6) else "medium" if p >= t else "low"


def score(rows: list[Customer]) -> list[dict]:
    model, meta = load_model()
    X = to_frame(rows)
    p = model.predict_proba(X)[:, 1]
    contrib = contributions(model, X)
    t = meta["threshold"]
    out = []
    for i, prob in enumerate(p):
        reasons, advice = reasons_and_advice(contrib.iloc[i]) if not contrib.empty else ([], [])
        out.append({"churn_probability": round(float(prob), 4), "risk": band(float(prob), t),
                    "contact": bool(prob >= t), "top_reasons": reasons, "advice": advice})
    return out


@app.get("/health")
def health():
    try:
        _, meta = load_model()
        return {"ok": True, "model": meta["model"]}
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/model-info")
def model_info():
    _, meta = load_model()
    return {k: meta[k] for k in ("model", "threshold", "test", "validation", "contact_everyone_savings_test", "rows", "churn_rate")} | {
        "assumptions": {"offer_cost": config.OFFER_COST, "months_of_revenue_kept": config.CUSTOMER_VALUE,
                        "offer_success_rate": config.OFFER_SUCCESS}}


@app.post("/predict")
def predict(c: Customer):
    return score([c])[0]


@app.post("/predict/batch")
def predict_batch(b: Batch):
    res = score(b.customers)
    order = sorted(range(len(res)), key=lambda i: -res[i]["churn_probability"])
    return {"predictions": res, "contact_first": [i for i in order if res[i]["contact"]][:50],
            "n_contact": sum(r["contact"] for r in res)}


@app.post("/drift")
def drift_check(b: Batch):
    _, meta = load_model()
    return drift(to_frame(b.customers), meta["reference"])


PAGE = (Path(__file__).parent / "page.html")


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE.read_text()
