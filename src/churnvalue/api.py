"""FastAPI service exposing CLV Regression and Churn Classification predictions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from churnvalue import __version__
from churnvalue.predict import CustomerPredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="ChurnValue ML API",
    description=(
        "Dual-task Machine Learning API predicting Customer Lifetime Value "
        "(Regression) and Customer Churn Risk (Classification)."
    ),
    version=__version__,
)


class CustomerInput(BaseModel):
    age: int = Field(38, ge=18, le=100)
    tenure_months: int = Field(10, ge=1, le=120)
    monthly_charges: float = Field(79.5, ge=5.0, le=500.0)
    avg_monthly_usage_hrs: float | None = Field(24.0, ge=0.0, le=300.0)
    support_tickets_6m: int = Field(3, ge=0, le=50)
    late_payments_12m: int = Field(1, ge=0, le=24)
    num_products: int = Field(2, ge=1, le=10)
    satisfaction_score: float | None = Field(2.6, ge=1.0, le=5.0)
    days_since_last_login: int = Field(18, ge=0, le=365)
    contract_type: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    payment_method: Literal[
        "Electronic check", "Credit card", "Bank transfer", "Mailed check"
    ] = "Electronic check"
    plan_tier: Literal["Basic", "Standard", "Pro", "Enterprise"] = "Standard"
    region: Literal["North", "South", "East", "West"] = "East"
    tech_support: Literal["Yes", "No"] | None = "No"


@lru_cache(maxsize=1)
def get_predictor() -> CustomerPredictor:
    return CustomerPredictor()


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict:
    try:
        predictor = get_predictor()
        return {
            "status": "ok",
            "version": __version__,
            "models_loaded": True,
            "regression_model": predictor.metadata.get("regression", {}).get("best_model"),
            "classification_model": predictor.metadata.get("classification", {}).get("best_model"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/model-info")
def model_info() -> dict:
    try:
        return get_predictor().metadata
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict")
def predict_both(customer: CustomerInput) -> dict:
    """Run both CLV regression and churn classification on a customer profile."""
    try:
        return get_predictor().predict(customer.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/regression")
def predict_regression(customer: CustomerInput) -> dict:
    """Predict Customer Lifetime Value (USD) only."""
    try:
        result = get_predictor().predict(customer.model_dump())
        return result["regression"]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict/classification")
def predict_classification(customer: CustomerInput) -> dict:
    """Predict customer churn probability and risk tier only."""
    try:
        result = get_predictor().predict(customer.model_dump())
        return result["classification"]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
