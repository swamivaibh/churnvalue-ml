"""API integration tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from churnvalue.api import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "age": 35,
    "tenure_months": 14,
    "monthly_charges": 88.5,
    "avg_monthly_usage_hrs": 32.0,
    "support_tickets_6m": 2,
    "late_payments_12m": 0,
    "num_products": 3,
    "satisfaction_score": 3.8,
    "days_since_last_login": 6,
    "contract_type": "One year",
    "payment_method": "Credit card",
    "plan_tier": "Standard",
    "region": "West",
    "tech_support": "Yes",
}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True


def test_ui_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "ChurnValue ML Studio" in response.text


def test_predict_both_endpoint():
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert "regression" in body
    assert "classification" in body
    assert body["regression"]["predicted_clv_usd"] > 0
    assert 0.0 <= body["classification"]["churn_probability"] <= 1.0
    assert body["revenue_at_risk_usd"] >= 0


def test_split_prediction_endpoints():
    reg_res = client.post("/predict/regression", json=SAMPLE_CUSTOMER)
    clf_res = client.post("/predict/classification", json=SAMPLE_CUSTOMER)
    assert reg_res.status_code == 200
    assert clf_res.status_code == 200
    assert "value_segment" in reg_res.json()
    assert "risk_tier" in clf_res.json()


def test_validation_rejects_invalid_input():
    bad = dict(SAMPLE_CUSTOMER, satisfaction_score=9.5)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
