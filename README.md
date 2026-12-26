# Telco Churn MLOps: predict who will leave, why, and what to offer

[![CI](https://github.com/Nseconds/telco-churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Nseconds/telco-churn-mlops/actions/workflows/ci.yml)

An end-to-end machine-learning system, not a notebook: data-quality checks, three models tracked in MLflow,
a decision threshold chosen by **money saved** rather than accuracy, per-customer explanations and retention
advice, a FastAPI service with a small web page, drift monitoring, Docker, CI that retrains and gates on quality,
and deployment to AWS Lambda.

Inspired by Anas Riad's video *Build & Deploy ML Churn model with FastAPI, MLFlow, Docker, & AWS*
(youtu.be/luJ64trcCwc). His repository has no license, so no code was copied: everything here is written from scratch.
Data: IBM Telco Customer Churn, Apache-2.0 ([IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)), 7,043 customers, 26.5% churn.

## Pipeline

```
CSV -> clean -> Pandera data contract -> features (sklearn Pipeline) -> 3 models (MLflow)
    -> pick best by validation PR-AUC -> threshold that maximises expected savings -> quality gate (test ROC-AUC >= 0.80)
    -> model.joblib + metadata.json -> FastAPI (predict, explain, advise, drift) -> Docker -> GitHub Actions -> AWS Lambda
```

## Results (validation set, 1409 customers; test set 1409)

| Model | ROC-AUC | PR-AUC | Recall at its threshold | Expected savings |
|---|---|---|---|---|
| Logistic Regression | 0.839 | 0.651 | 0.80 | $41,255 |
| Random Forest | 0.836 | 0.639 | 0.86 | $40,535 |
| Lightgbm | 0.836 | 0.646 | 0.71 | $40,111 |

Chosen: **logistic regression**, threshold **0.47**. On the held-out test set: ROC-AUC **0.8465**, PR-AUC **0.6559**,
recall **82%**, precision **50%**, expected savings **$37,823** vs **$11,195** for offering everyone a discount
(3.4x).

**Business assumptions** (`src/churn/config.py`, change and retrain): a retention offer costs $50 per customer contacted;
25% of contacted churners accept and stay; a saved customer is worth 12 months of their monthly charge.

## API

| Endpoint | What it does |
|---|---|
| `GET /` | web page to try one customer |
| `POST /predict` | churn probability, risk band, top 3 reasons (logistic-regression contributions; native SHAP values if LightGBM wins), suggested retention actions |
| `POST /predict/batch` | up to 1,000 customers, plus who to contact first |
| `POST /drift` | Population Stability Index per feature vs the training data; recommends retraining when PSI >= 0.25 |
| `GET /model-info` | model, threshold, metrics and assumptions |

```bash
curl -X POST localhost:8080/predict -H 'content-type: application/json' \
  -d '{"tenure": 1, "MonthlyCharges": 95, "Contract": "Month-to-month"}'
# {"churn_probability": 0.895, "risk": "high", "contact": true,
#  "top_reasons": [{"feature": "tenure"}, {"feature": "Contract"}, ...],
#  "advice": ["New customer: assign onboarding support in the first months.", "Offer a discounted one- or two-year contract."]}
```

## Run it

```bash
pip install -r requirements-train.txt
cd src && python -m churn.train && cd ..        # trains 3 models, logs to MLflow (mlflow.db)
python -m pytest -q tests                        # 10 tests
PYTHONPATH=src uvicorn churn.api:app --port 8080  # http://localhost:8080
mlflow ui --backend-store-uri sqlite:///mlflow.db  # compare runs
docker build -t churn-api . && docker run -p 8080:8080 churn-api
```

## CI/CD

- **CI** (`.github/workflows/ci.yml`): retrains from scratch, fails if test ROC-AUC < 0.80, runs the tests, builds the Docker image and calls `/predict` inside the running container.
- **Deploy** (`.github/workflows/deploy-aws.yml`): pushes the image to Amazon ECR and runs it on AWS Lambda (Mumbai) behind a public Function URL, using the [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) (Apache-2.0). GitHub signs in with OIDC, so there are no AWS access keys. Lambda instead of ECS Fargate + load balancer keeps the cost at zero for a demo.

## License

MIT. See [LICENSE](LICENSE).
