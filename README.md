# ChurnValue ML

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://swamivaibh-churnvalue-ml-streamlit-app-zwkwzc.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

**Live Demo:** [swamivaibh-churnvalue-ml-streamlit-app-zwkwzc.streamlit.app](https://swamivaibh-churnvalue-ml-streamlit-app-zwkwzc.streamlit.app)

An end-to-end **dual-task Machine Learning project** combining **Regression** and **Classification** in one production-structured repository:

- **Regression Task:** Predict continuous **Customer Lifetime Value (CLV, USD)**
- **Classification Task:** Predict binary **Customer Churn Risk (`0 = Retain`, `1 = Churn`)**

Together, the two predictions compute **Expected Revenue at Risk (`CLV × P(Churn)`)** to prioritize high-value retention outreach.

---

## Highlights

- **Zero-leakage dual-task pipeline:** Single stratified train/test split (`80/20`) with independent targets derived purely from observable features.
- **Reusable scikit-learn preprocessing:** Custom [`CustomerFeatureEngineer`](src/churnvalue/features.py) + `ColumnTransformer` handling imputation, scaling, and unseen categories.
- **Multi-model benchmarking + tuning:** Compares **6 regressors** (5-fold CV) and **5 classifiers** (5-fold Stratified CV) with `GridSearchCV` tuning and out-of-fold F1 threshold optimization.
- **Interactive web UI & REST API:** FastAPI service serving `/predict`, `/predict/regression`, `/predict/classification`, `/model-info`, `/health`, OpenAPI docs (`/docs`), and a clean dark-mode prediction studio at `/`.
- **Reproducible & CI-ready:** Deterministic dataset generator, persisted model artifacts, high-resolution diagnostic plots, `pytest` suite, `Dockerfile`, and GitHub Actions workflow.

---

## Exploratory Data Analysis

Generated from **6,000 subscription customers** (`23.50%` churn rate, mean CLV `$5,500.89`, range `$120 – $25,000`, with 445 intentionally injected missing cells to exercise imputation pipelines):

![EDA Overview](artifacts/figures/eda_overview.png)

---

## Model Benchmarks

### 1. Regression — Customer Lifetime Value (USD)

| Model | 5-Fold CV R² | Test R² | Test RMSE | Test MAE | Test MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Tuned)** | **0.9661** ± 0.0027 | **0.9633** | **$743.56** | **$504.23** | **11.48%** |
| Gradient Boosting | 0.9650 ± 0.0029 | 0.9628 | $748.76 | $506.53 | 11.39% |
| HistGradientBoosting | 0.9638 ± 0.0026 | 0.9622 | $755.08 | $510.85 | 11.44% |
| Random Forest | 0.9527 ± 0.0036 | 0.9517 | $852.91 | $593.28 | 15.12% |
| Linear Regression | 0.8701 ± 0.0066 | 0.8734 | $1,381.13 | $967.50 | 26.79% |
| Ridge Regression | 0.8701 ± 0.0066 | 0.8734 | $1,381.19 | $967.28 | 26.78% |

*Best tuned hyperparameters:* `learning_rate=0.05`, `max_depth=4`, `n_estimators=320`, `subsample=0.85`.

![Regression Comparison](artifacts/figures/regression_comparison.png)
![Regression Diagnostics](artifacts/figures/regression_diagnostics.png)

---

### 2. Classification — Customer Churn Prediction

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (t=0.50) | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (balanced)** | **0.9015** ± 0.0047 | **0.9028** | **0.7599** | 0.6696 | 0.5662 | 0.8191 | 0.8100 |
| Gradient Boosting (Tuned) | 0.8957 ± 0.0061 | 0.8947 | 0.7385 | 0.6293 | 0.7235 | 0.5567 | 0.8458 |
| Gradient Boosting | 0.8940 ± 0.0063 | 0.8939 | 0.7397 | 0.6307 | 0.7215 | 0.5603 | 0.8458 |
| HistGradientBoosting | 0.8871 ± 0.0090 | 0.8899 | 0.7360 | 0.6635 | 0.6029 | 0.7376 | 0.8242 |
| Random Forest | 0.8861 ± 0.0070 | 0.8903 | 0.7277 | 0.6751 | 0.6080 | 0.7589 | 0.8283 |

> **Threshold Optimization:** Because `LogisticRegression(class_weight="balanced")` up-weights the minority class, selecting the optimal F1 threshold via out-of-fold probabilities yields **`t = 0.65`**, improving holdout **F1 from `0.6696` → `0.6974`**, **Precision from `0.5662` → `0.6733`**, and **Accuracy from `81.00%` → `85.25%`** (Recall `0.7234`).

![Classification Comparison](artifacts/figures/classification_comparison.png)
![ROC and PR Curves](artifacts/figures/classification_roc_pr.png)
![Confusion Matrix](artifacts/figures/classification_confusion_matrix.png)

---

### 3. Feature Importance (Both Tasks Side-by-Side)

Permutation importance reveals distinct business drivers for each target:
- **CLV (Regression)** is driven primarily by `monthly_charges`, `tenure_months`, and `contract_type`.
- **Churn (Classification)** is driven by `contract_type`, `days_since_last_login`, `tenure_months`, `satisfaction_score`, `monthly_charges`, `support_tickets_6m`, and `late_payments_12m`.

> **Key Takeaway:** Model selection is data-driven rather than assuming one model family wins everything — non-linear **Gradient Boosting** excels on multiplicative CLV interactions (`R² = 0.9633` vs `0.8734` linear), while regularized **Logistic Regression** generalizes best on the smooth churn log-odds boundary (`ROC-AUC = 0.9028`).

![Feature Importance](artifacts/figures/feature_importance.png)

---

## Project Structure

```text
churnvalue-ml/
├── .github/workflows/ci.yml        # GitHub Actions pytest workflow
├── artifacts/
│   ├── figures/                    # 7 evaluation & diagnostic PNG charts
│   ├── metrics/
│   │   └── evaluation_summary.json # Machine-readable benchmark metrics
│   └── models/
│       ├── clv_regressor.joblib    # Tuned Gradient Boosting regressor
│       └── churn_classifier.joblib # Balanced Logistic Regression classifier
├── data/
│   └── customer_data.csv           # 6,000-row synthetic SaaS dataset
├── src/churnvalue/
│   ├── config.py                   # Paths, schema, and constants
│   ├── data_generator.py           # Reproducible dataset generator
│   ├── features.py                 # Feature engineering + ColumnTransformer
│   ├── train.py                    # Benchmarking, tuning, artifact export
│   ├── evaluate.py                 # Matplotlib/Seaborn visual diagnostics
│   ├── predict.py                  # Inference engine + CLI
│   ├── api.py                      # FastAPI REST service
│   └── static/index.html           # Interactive prediction studio UI
├── tests/
│   ├── test_pipeline.py            # Data, preprocessing & inference tests
│   └── test_api.py                 # FastAPI endpoint integration tests
├── .streamlit/config.toml          # Streamlit dark theme & server config
├── streamlit_app.py                # Streamlit Community Cloud web app
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/swamivaibh/churnvalue-ml.git
cd churnvalue-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the training & evaluation pipeline (optional — artifacts are already included)

```bash
PYTHONPATH=src python -m churnvalue.data_generator
PYTHONPATH=src python -m churnvalue.train
```

### 3. Make predictions via CLI

```bash
PYTHONPATH=src python -m churnvalue.predict \
  --tenure-months 6 \
  --monthly-charges 95 \
  --support-tickets-6m 5 \
  --late-payments-12m 2 \
  --satisfaction-score 2.1 \
  --contract-type "Month-to-month"
```

### 4. Launch the Streamlit Dashboard (Local or Streamlit Cloud)

**Live App:** https://swamivaibh-churnvalue-ml-streamlit-app-zwkwzc.streamlit.app

```bash
streamlit run streamlit_app.py
```

Or deploy your own copy on **Streamlit Community Cloud** (`https://share.streamlit.io`):
- **Repository:** `swamivaibh/churnvalue-ml`
- **Branch:** `main`
- **Main file path:** `streamlit_app.py`

### 5. Launch the interactive FastAPI Web UI & REST API

```bash
PYTHONPATH=src uvicorn churnvalue.api:app --reload
```

- **Prediction Studio UI:** `http://127.0.0.1:8000/`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
- **Model Metrics JSON:** `http://127.0.0.1:8000/model-info`

Example `curl` request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 38,
    "tenure_months": 10,
    "monthly_charges": 79.5,
    "avg_monthly_usage_hrs": 24.0,
    "support_tickets_6m": 3,
    "late_payments_12m": 1,
    "num_products": 2,
    "satisfaction_score": 2.6,
    "days_since_last_login": 18,
    "contract_type": "Month-to-month",
    "payment_method": "Electronic check",
    "plan_tier": "Standard",
    "region": "East",
    "tech_support": "No"
  }'
```

### 6. Run tests

```bash
pytest
```

### 7. Run with Docker

```bash
docker build -t churnvalue-ml .
docker run -p 8000:8000 churnvalue-ml
```

---

## License

Released under the [MIT License](LICENSE).
