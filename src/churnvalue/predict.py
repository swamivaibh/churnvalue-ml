"""Reusable inference engine and CLI for CLV & Churn predictions."""

from __future__ import annotations

import argparse
import json
from typing import Any

import joblib
import pandas as pd

from churnvalue.config import (
    CLASSIFICATION_MODEL_PATH,
    FEATURE_COLUMNS,
    METRICS_SUMMARY_PATH,
    REGRESSION_MODEL_PATH,
)


def _classify_risk_tier(probability: float) -> tuple[str, str]:
    """Map churn probability to a human-readable risk tier and retention action."""
    if probability >= 0.65:
        return "High", "Prioritize proactive outreach with tailored retention offer."
    if probability >= 0.35:
        return "Medium", "Enroll in engagement check-in and highlight unused features."
    return "Low", "Maintain standard lifecycle communication and upsell path."


def _classify_value_segment(clv: float) -> str:
    """Bucket predicted Customer Lifetime Value into a business value segment."""
    if clv >= 5500:
        return "Platinum"
    if clv >= 2800:
        return "Gold"
    if clv >= 1200:
        return "Silver"
    return "Bronze"


class CustomerPredictor:
    """Loads persisted regression and classification pipelines for inference."""

    def __init__(self) -> None:
        if not REGRESSION_MODEL_PATH.exists() or not CLASSIFICATION_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model artifacts not found. Run `python -m churnvalue.train` first."
            )
        self.reg_model = joblib.load(REGRESSION_MODEL_PATH)
        self.clf_model = joblib.load(CLASSIFICATION_MODEL_PATH)
        self.metadata: dict[str, Any] = {}
        self.threshold: float = 0.5

        if METRICS_SUMMARY_PATH.exists():
            self.metadata = json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
            self.threshold = float(
                self.metadata.get("classification", {}).get("optimal_f1_threshold", 0.5)
            )

    def predict(self, customer: dict[str, Any]) -> dict[str, Any]:
        """Predict both CLV (regression) and churn risk (classification) for one customer."""
        row = {col: customer.get(col) for col in FEATURE_COLUMNS}
        frame = pd.DataFrame([row])

        predicted_clv = float(max(0.0, self.reg_model.predict(frame)[0]))
        churn_prob = float(self.clf_model.predict_proba(frame)[0, 1])
        will_churn = bool(churn_prob >= self.threshold)
        risk_tier, action = _classify_risk_tier(churn_prob)

        return {
            "regression": {
                "predicted_clv_usd": round(predicted_clv, 2),
                "value_segment": _classify_value_segment(predicted_clv),
            },
            "classification": {
                "churn_probability": round(churn_prob, 4),
                "churn_prediction": int(will_churn),
                "label": "Churn" if will_churn else "Retain",
                "decision_threshold": self.threshold,
                "risk_tier": risk_tier,
            },
            "recommended_action": action,
            "revenue_at_risk_usd": round(predicted_clv * churn_prob, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict Customer Lifetime Value (regression) and Churn (classification)."
    )
    parser.add_argument("--age", type=int, default=38)
    parser.add_argument("--tenure-months", type=int, default=10)
    parser.add_argument("--monthly-charges", type=float, default=79.5)
    parser.add_argument("--avg-monthly-usage-hrs", type=float, default=24.0)
    parser.add_argument("--support-tickets-6m", type=int, default=3)
    parser.add_argument("--late-payments-12m", type=int, default=1)
    parser.add_argument("--num-products", type=int, default=2)
    parser.add_argument("--satisfaction-score", type=float, default=2.6)
    parser.add_argument("--days-since-last-login", type=int, default=18)
    parser.add_argument("--contract-type", type=str, default="Month-to-month")
    parser.add_argument("--payment-method", type=str, default="Electronic check")
    parser.add_argument("--plan-tier", type=str, default="Standard")
    parser.add_argument("--region", type=str, default="East")
    parser.add_argument("--tech-support", type=str, default="No")
    args = parser.parse_args()

    payload = {
        "age": args.age,
        "tenure_months": args.tenure_months,
        "monthly_charges": args.monthly_charges,
        "avg_monthly_usage_hrs": args.avg_monthly_usage_hrs,
        "support_tickets_6m": args.support_tickets_6m,
        "late_payments_12m": args.late_payments_12m,
        "num_products": args.num_products,
        "satisfaction_score": args.satisfaction_score,
        "days_since_last_login": args.days_since_last_login,
        "contract_type": args.contract_type,
        "payment_method": args.payment_method,
        "plan_tier": args.plan_tier,
        "region": args.region,
        "tech_support": args.tech_support,
    }

    predictor = CustomerPredictor()
    print(json.dumps(predictor.predict(payload), indent=2))


if __name__ == "__main__":
    main()
