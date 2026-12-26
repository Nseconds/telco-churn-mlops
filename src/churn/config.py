"""Paths and the business assumptions used to pick the decision threshold."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "telco_churn.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
META_PATH = ARTIFACTS / "metadata.json"
MLFLOW_DB = ROOT / "mlflow.db"

TARGET = "Churn"
SEED = 42

# Business assumptions (change them and retrain; the threshold follows):
# a retention offer (about one month free plus the call) costs OFFER_COST per customer contacted; a churner who accepts it stays and we keep
# CUSTOMER_VALUE (about 12 months of revenue); OFFER_SUCCESS of contacted churners accept.
OFFER_COST = 50.0
CUSTOMER_VALUE = 12  # months of MonthlyCharges kept when a churner is saved
OFFER_SUCCESS = 0.25

# Minimum quality to ship: CI fails if the test ROC-AUC is below this.
MIN_TEST_ROC_AUC = 0.80

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
ENGINEERED = ["avg_monthly_spend", "n_services", "is_new_customer"]
