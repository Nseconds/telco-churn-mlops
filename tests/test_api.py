from fastapi.testclient import TestClient

from churn.api import app

client = TestClient(app)
RISKY = {"tenure": 1, "MonthlyCharges": 95.0, "Contract": "Month-to-month", "InternetService": "Fiber optic",
         "PaymentMethod": "Electronic check", "TechSupport": "No", "OnlineSecurity": "No"}
LOYAL = {"tenure": 70, "MonthlyCharges": 25.0, "Contract": "Two year", "InternetService": "No", "PhoneService": "Yes",
         "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service", "DeviceProtection": "No internet service",
         "TechSupport": "No internet service", "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
         "PaymentMethod": "Bank transfer (automatic)", "PaperlessBilling": "No"}


def test_health_and_info():
    assert client.get("/health").json()["ok"]
    info = client.get("/model-info").json()
    assert 0 < info["threshold"] < 1 and info["test"]["roc_auc"] >= 0.8


def test_risky_vs_loyal_customer():
    risky = client.post("/predict", json=RISKY).json()
    loyal = client.post("/predict", json=LOYAL).json()
    assert risky["churn_probability"] > 0.6 and risky["contact"] and risky["top_reasons"]
    assert any("contract" in a.lower() for a in risky["advice"])
    assert loyal["churn_probability"] < 0.1 and not loyal["contact"]


def test_batch_orders_contacts():
    r = client.post("/predict/batch", json={"customers": [LOYAL, RISKY]}).json()
    assert r["contact_first"] == [1] and r["n_contact"] == 1


def test_validation_errors():
    assert client.post("/predict", json={**RISKY, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json={"MonthlyCharges": 50}).status_code == 422


def test_page():
    assert "Churn Predictor" in client.get("/").text
