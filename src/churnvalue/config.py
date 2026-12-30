"""Central configuration for paths, schemas, and model training defaults."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DATA_PATH = DATA_DIR / "customer_data.csv"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

REGRESSION_MODEL_PATH = MODELS_DIR / "clv_regressor.joblib"
CLASSIFICATION_MODEL_PATH = MODELS_DIR / "churn_classifier.joblib"
METRICS_SUMMARY_PATH = METRICS_DIR / "evaluation_summary.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
DATASET_SIZE = 6000

REGRESSION_TARGET = "customer_lifetime_value"
CLASSIFICATION_TARGET = "churn"

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "monthly_charges",
    "avg_monthly_usage_hrs",
    "support_tickets_6m",
    "late_payments_12m",
    "num_products",
    "satisfaction_score",
    "days_since_last_login",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "payment_method",
    "plan_tier",
    "region",
    "tech_support",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

CATEGORY_CHOICES = {
    "contract_type": ["Month-to-month", "One year", "Two year"],
    "payment_method": [
        "Electronic check",
        "Credit card",
        "Bank transfer",
        "Mailed check",
    ],
    "plan_tier": ["Basic", "Standard", "Pro", "Enterprise"],
    "region": ["North", "South", "East", "West"],
    "tech_support": ["Yes", "No"],
}
