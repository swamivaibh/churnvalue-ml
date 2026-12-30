"""Reproducible synthetic dataset generator for dual-task CLV & Churn modeling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churnvalue.config import (
    CLASSIFICATION_TARGET,
    DATA_PATH,
    DATASET_SIZE,
    RANDOM_STATE,
    REGRESSION_TARGET,
)


def generate_customer_dataset(
    n_samples: int = DATASET_SIZE,
    random_state: int = RANDOM_STATE,
    missing_rate: float = 0.025,
) -> pd.DataFrame:
    """Generate a realistic subscription customer dataset for regression and classification.

    Produces two independent targets derived purely from observable features + noise
    (no target-to-target leakage):
      - ``customer_lifetime_value`` (float, USD): continuous regression target
      - ``churn`` (int, 0 or 1): binary classification target (~26% positive rate)
    """
    rng = np.random.default_rng(random_state)

    # Categorical attributes
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.52, 0.26, 0.22],
    )
    payment_method = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        size=n_samples,
        p=[0.32, 0.29, 0.24, 0.15],
    )
    plan_tier = rng.choice(
        ["Basic", "Standard", "Pro", "Enterprise"],
        size=n_samples,
        p=[0.30, 0.34, 0.24, 0.12],
    )
    region = rng.choice(["North", "South", "East", "West"], size=n_samples)
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58])

    # Numeric attributes with realistic correlations
    age = np.clip(rng.normal(39, 12, size=n_samples), 18, 78).astype(int)

    contract_tenure_boost = np.select(
        [contract_type == "Month-to-month", contract_type == "One year", contract_type == "Two year"],
        [14.0, 30.0, 46.0],
    )
    tenure_months = np.clip(
        rng.gamma(shape=2.6, scale=contract_tenure_boost / 2.6, size=n_samples) + 1,
        1,
        72,
    ).astype(int)

    tier_base_charge = np.select(
        [
            plan_tier == "Basic",
            plan_tier == "Standard",
            plan_tier == "Pro",
            plan_tier == "Enterprise",
        ],
        [29.0, 58.0, 96.0, 165.0],
    )
    num_products = np.clip(
        rng.poisson(lam=np.select(
            [plan_tier == "Basic", plan_tier == "Standard", plan_tier == "Pro", plan_tier == "Enterprise"],
            [1.3, 2.1, 3.0, 4.1],
        )) + 1,
        1,
        6,
    )
    support_addon = np.where(tech_support == "Yes", 12.0, 0.0)
    monthly_charges = np.round(
        np.clip(
            tier_base_charge + (num_products - 1) * 9.5 + support_addon + rng.normal(0, 7.5, size=n_samples),
            18.0,
            280.0,
        ),
        2,
    )

    avg_monthly_usage_hrs = np.round(
        np.clip(
            12.0
            + num_products * 6.5
            + np.select([plan_tier == "Basic", plan_tier == "Standard", plan_tier == "Pro", plan_tier == "Enterprise"], [0, 8, 18, 30])
            + rng.normal(0, 9.0, size=n_samples),
            1.0,
            140.0,
        ),
        1,
    )

    satisfaction_score = np.round(
        np.clip(
            3.35
            + np.where(tech_support == "Yes", 0.35, -0.15)
            + 0.012 * tenure_months
            + rng.normal(0, 0.9, size=n_samples),
            1.0,
            5.0,
        ),
        1,
    )

    support_tickets_6m = np.clip(
        rng.poisson(lam=np.clip(3.2 - 0.55 * satisfaction_score + 0.012 * monthly_charges, 0.4, 8.0)),
        0,
        14,
    )

    late_payments_12m = np.clip(
        rng.poisson(lam=np.where(payment_method == "Electronic check", 1.3, 0.55)
                    + np.where(contract_type == "Month-to-month", 0.45, 0.0)),
        0,
        8,
    )

    days_since_last_login = np.clip(
        rng.exponential(
            scale=np.clip(18.0 - 0.12 * avg_monthly_usage_hrs + 2.2 * (5.0 - satisfaction_score), 2.5, 25.0)
        ),
        0,
        90,
    ).astype(int)

    # --- Binary Classification Target: churn ---
    logit = (
        -1.35
        + np.where(contract_type == "Month-to-month", 1.35, 0.0)
        + np.where(contract_type == "One year", -0.25, 0.0)
        + np.where(contract_type == "Two year", -1.45, 0.0)
        + np.where(payment_method == "Electronic check", 0.48, 0.0)
        + np.where(tech_support == "No", 0.42, -0.20)
        - 0.048 * tenure_months
        + 0.011 * monthly_charges
        - 0.028 * avg_monthly_usage_hrs
        + 0.34 * support_tickets_6m
        + 0.52 * late_payments_12m
        - 0.62 * satisfaction_score
        + 0.068 * days_since_last_login
        - 0.18 * num_products
        + 0.008 * np.maximum(age - 55, 0)
        # Non-linear interaction: unhappy month-to-month customers spike in churn
        + 0.55 * ((contract_type == "Month-to-month") & (satisfaction_score < 2.8)).astype(float)
        + rng.normal(0, 0.45, size=n_samples)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_samples) < churn_prob).astype(int)

    # --- Continuous Regression Target: customer_lifetime_value (USD) ---
    contract_multiplier = np.select(
        [contract_type == "Month-to-month", contract_type == "One year", contract_type == "Two year"],
        [0.82, 1.18, 1.48],
    )
    region_factor = np.select(
        [region == "North", region == "South", region == "East", region == "West"],
        [1.04, 0.94, 1.08, 1.00],
    )
    base_value = (
        monthly_charges * (tenure_months * 0.72 + 11.5) * contract_multiplier * region_factor
        + 210.0 * num_products
        + 14.5 * avg_monthly_usage_hrs
        + 240.0 * satisfaction_score
        - 175.0 * late_payments_12m
        - 95.0 * support_tickets_6m
        - 14.0 * days_since_last_login
        + np.where(tech_support == "Yes", 320.0, 0.0)
        + 0.09 * monthly_charges * avg_monthly_usage_hrs
    )
    # Realistic heteroscedastic noise proportional to account size
    noise = rng.normal(0, 0.08 * np.maximum(base_value, 400.0) + 120.0)
    clv = np.round(np.clip(base_value + noise, 120.0, 25000.0), 2)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i + 1:05d}" for i in range(n_samples)],
            "age": age,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "avg_monthly_usage_hrs": avg_monthly_usage_hrs,
            "support_tickets_6m": support_tickets_6m,
            "late_payments_12m": late_payments_12m,
            "num_products": num_products,
            "satisfaction_score": satisfaction_score,
            "days_since_last_login": days_since_last_login,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "plan_tier": plan_tier,
            "region": region,
            "tech_support": tech_support,
            REGRESSION_TARGET: clv,
            CLASSIFICATION_TARGET: churn,
        }
    )

    # Inject small percentage of missing values in select columns to test imputation pipelines
    if missing_rate > 0:
        for col in ["avg_monthly_usage_hrs", "satisfaction_score", "tech_support"]:
            mask = rng.uniform(0, 1, size=n_samples) < missing_rate
            df.loc[mask, col] = np.nan

    return df


def save_dataset(output_path: Path = DATA_PATH, **kwargs) -> Path:
    """Generate and persist the customer dataset as CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_customer_dataset(**kwargs)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    path = save_dataset()
    loaded = pd.read_csv(path)
    print(f"Saved {len(loaded):,} rows to {path}")
    print(f"Churn rate: {loaded[CLASSIFICATION_TARGET].mean():.2%}")
    print(
        f"CLV range: ${loaded[REGRESSION_TARGET].min():,.2f} - "
        f"${loaded[REGRESSION_TARGET].max():,.2f} "
        f"(mean ${loaded[REGRESSION_TARGET].mean():,.2f})"
    )
