"""Shared feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churnvalue.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ENGINEERED_FEATURES = [
    "tickets_per_month",
    "charge_per_product",
    "engagement_ratio",
]


class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain-specific interaction features without modifying input in place."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        tenure = df["tenure_months"].astype(float).clip(lower=1.0)
        products = df["num_products"].astype(float).clip(lower=1.0)
        usage = df["avg_monthly_usage_hrs"].astype(float)
        days_inactive = df["days_since_last_login"].astype(float).clip(lower=0.0)

        df["tickets_per_month"] = df["support_tickets_6m"].astype(float) / tenure
        df["charge_per_product"] = df["monthly_charges"].astype(float) / products
        df["engagement_ratio"] = usage / (days_inactive + 1.0)
        return df


def build_preprocessor() -> Pipeline:
    """Build reusable feature engineering + imputation + encoding + scaling pipeline."""
    numeric_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("engineer", CustomerFeatureEngineer()),
            ("preprocess", column_transformer),
        ]
    )


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract clean output feature names from a fitted preprocessor."""
    ct: ColumnTransformer = preprocessor.named_steps["preprocess"]
    names = list(ct.get_feature_names_out())
    return [name.replace("num__", "").replace("cat__", "") for name in names]
