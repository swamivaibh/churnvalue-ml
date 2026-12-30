"""Unit tests for data generation, feature preprocessing, and inference."""

from __future__ import annotations

import numpy as np

from churnvalue.config import (
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    REGRESSION_TARGET,
)
from churnvalue.data_generator import generate_customer_dataset
from churnvalue.features import build_preprocessor, get_feature_names
from churnvalue.predict import CustomerPredictor


def test_data_generator_schema_and_determinism():
    df1 = generate_customer_dataset(n_samples=300, random_state=7)
    df2 = generate_customer_dataset(n_samples=300, random_state=7)

    assert df1.equals(df2)
    assert set(FEATURE_COLUMNS).issubset(df1.columns)
    assert REGRESSION_TARGET in df1.columns
    assert CLASSIFICATION_TARGET in df1.columns
    assert set(df1[CLASSIFICATION_TARGET].unique()).issubset({0, 1})
    assert (df1[REGRESSION_TARGET] > 0).all()


def test_preprocessor_handles_missing_and_unseen_categories():
    df = generate_customer_dataset(n_samples=200, random_state=42, missing_rate=0.05)
    prep = build_preprocessor()
    X_transformed = prep.fit_transform(df[FEATURE_COLUMNS])

    assert X_transformed.shape[0] == len(df)
    assert not np.isnan(X_transformed).any()
    assert len(get_feature_names(prep)) == X_transformed.shape[1]

    sample = df[FEATURE_COLUMNS].iloc[[0]].copy()
    sample.loc[sample.index[0], "region"] = "Antarctica"
    sample.loc[sample.index[0], "satisfaction_score"] = np.nan
    out = prep.transform(sample)
    assert not np.isnan(out).any()


def test_predictor_distinguishes_at_risk_vs_loyal_customers():
    predictor = CustomerPredictor()

    at_risk = {
        "age": 42,
        "tenure_months": 3,
        "monthly_charges": 105.0,
        "avg_monthly_usage_hrs": 8.0,
        "support_tickets_6m": 7,
        "late_payments_12m": 3,
        "num_products": 1,
        "satisfaction_score": 1.6,
        "days_since_last_login": 38,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "plan_tier": "Pro",
        "region": "South",
        "tech_support": "No",
    }
    loyal = {
        "age": 36,
        "tenure_months": 58,
        "monthly_charges": 182.0,
        "avg_monthly_usage_hrs": 78.0,
        "support_tickets_6m": 0,
        "late_payments_12m": 0,
        "num_products": 5,
        "satisfaction_score": 4.8,
        "days_since_last_login": 1,
        "contract_type": "Two year",
        "payment_method": "Credit card",
        "plan_tier": "Enterprise",
        "region": "East",
        "tech_support": "Yes",
    }

    res_risk = predictor.predict(at_risk)
    res_loyal = predictor.predict(loyal)

    assert res_risk["classification"]["churn_probability"] > res_loyal["classification"]["churn_probability"]
    assert res_loyal["regression"]["predicted_clv_usd"] > res_risk["regression"]["predicted_clv_usd"]
    assert res_risk["classification"]["risk_tier"] == "High"
    assert res_loyal["classification"]["risk_tier"] == "Low"
