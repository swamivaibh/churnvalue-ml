"""Streamlit web application for ChurnValue ML (CLV Regression & Churn Classification)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churnvalue.config import (
    CATEGORY_CHOICES,
    DATA_PATH,
    FIGURES_DIR,
    METRICS_SUMMARY_PATH,
)
from churnvalue.predict import CustomerPredictor

st.set_page_config(
    page_title="ChurnValue ML — CLV & Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for polished metric cards and badges
st.markdown(
    """
    <style>
      .metric-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 12px;
      }
      .metric-label {
        color: #94A3B8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
      }
      .metric-value {
        color: #F8FAFC;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
      }
      .metric-sub {
        color: #CBD5E1;
        font-size: 0.88rem;
        margin-top: 6px;
      }
      .tier-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-left: 8px;
        vertical-align: middle;
      }
      .tier-Low { background: rgba(16, 185, 129, 0.22); color: #34D399; }
      .tier-Medium { background: rgba(245, 158, 11, 0.22); color: #FBBF24; }
      .tier-High { background: rgba(239, 68, 68, 0.22); color: #F87171; }
      .action-callout {
        border-left: 4px solid #3B82F6;
        background: rgba(59, 130, 246, 0.12);
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        color: #DBEAFE;
        font-size: 0.94rem;
        margin-top: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


PRESETS = {
    "Default": {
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
        "tech_support": "No",
    },
    "At-Risk Customer": {
        "age": 42,
        "tenure_months": 4,
        "monthly_charges": 102.0,
        "avg_monthly_usage_hrs": 11.0,
        "support_tickets_6m": 6,
        "late_payments_12m": 3,
        "num_products": 1,
        "satisfaction_score": 1.8,
        "days_since_last_login": 34,
        "contract_type": "Month-to-month",
        "payment_method": "Electronic check",
        "plan_tier": "Pro",
        "region": "South",
        "tech_support": "No",
    },
    "Loyal VIP": {
        "age": 36,
        "tenure_months": 54,
        "monthly_charges": 178.0,
        "avg_monthly_usage_hrs": 74.0,
        "support_tickets_6m": 1,
        "late_payments_12m": 0,
        "num_products": 5,
        "satisfaction_score": 4.7,
        "days_since_last_login": 2,
        "contract_type": "Two year",
        "payment_method": "Credit card",
        "plan_tier": "Enterprise",
        "region": "East",
        "tech_support": "Yes",
    },
}


@st.cache_resource(show_spinner="Loading trained ML models...")
def load_predictor() -> CustomerPredictor:
    """Load persisted pipelines, retraining automatically if unavailable/incompatible."""
    try:
        return CustomerPredictor()
    except Exception:
        from churnvalue.train import run_training

        run_training(generate_plots=False)
        return CustomerPredictor()


@st.cache_data
def load_metrics() -> dict:
    if METRICS_SUMMARY_PATH.exists():
        return json.loads(METRICS_SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        from churnvalue.data_generator import save_dataset

        save_dataset(DATA_PATH)
    return pd.read_csv(DATA_PATH)


def _apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[key] = value


# Initialize session state defaults once
for _k, _v in PRESETS["Default"].items():
    st.session_state.setdefault(_k, _v)

# Header
st.title("📊 ChurnValue ML")
st.caption(
    "Dual-task Machine Learning studio: **Customer Lifetime Value (Regression)** & "
    "**Customer Churn Risk (Classification)**"
)

predictor = load_predictor()
metrics = load_metrics()

# Sidebar: quick presets & model summary
with st.sidebar:
    st.header("Quick Presets")
    c1, c2 = st.columns(2)
    c1.button("At-Risk", on_click=_apply_preset, args=("At-Risk Customer",), width="stretch")
    c2.button("Loyal VIP", on_click=_apply_preset, args=("Loyal VIP",), width="stretch")
    st.button("Reset Default", on_click=_apply_preset, args=("Default",), width="stretch")

    st.divider()
    st.subheader("Deployed Models")
    reg_info = metrics.get("regression", {})
    clf_info = metrics.get("classification", {})
    st.markdown(f"**Regression:** {reg_info.get('best_model', 'Gradient Boosting')}")
    if reg_info.get("best_metrics"):
        st.caption(
            f"Test R²: `{reg_info['best_metrics']['test_r2']:.4f}` · "
            f"RMSE: `${reg_info['best_metrics']['test_rmse']:,.0f}`"
        )
    st.markdown(f"**Classification:** {clf_info.get('best_model', 'Logistic Regression')}")
    if clf_info.get("best_metrics_optimal_threshold"):
        opt = clf_info["best_metrics_optimal_threshold"]
        st.caption(
            f"ROC-AUC: `{opt['test_roc_auc']:.4f}` · "
            f"F1 (`t={clf_info.get('optimal_f1_threshold', 0.5):.2f}`): `{opt['test_f1']:.4f}`"
        )

    st.divider()
    st.markdown("[GitHub Repository ↗](https://github.com/swamivaibh/churnvalue-ml)")

tab_predict, tab_models, tab_data = st.tabs(
    ["🔮 Predict", "📈 Model Benchmarks", "🗂️ Dataset & EDA"]
)

# --- Tab 1: Interactive Dual-Task Prediction ---
with tab_predict:
    col_inputs, col_results = st.columns([1.25, 1.0], gap="large")

    with col_inputs:
        st.subheader("Customer Profile")
        i1, i2 = st.columns(2)
        with i1:
            age = st.number_input("Age", min_value=18, max_value=100, key="age")
            monthly_charges = st.number_input(
                "Monthly Charges (USD)", min_value=5.0, max_value=500.0, step=0.5, key="monthly_charges"
            )
            support_tickets_6m = st.number_input(
                "Support Tickets (last 6m)", min_value=0, max_value=50, key="support_tickets_6m"
            )
            num_products = st.slider("Number of Products", min_value=1, max_value=10, key="num_products")
            days_since_last_login = st.number_input(
                "Days Since Last Login", min_value=0, max_value=365, key="days_since_last_login"
            )
            contract_type = st.selectbox(
                "Contract Type", options=CATEGORY_CHOICES["contract_type"], key="contract_type"
            )
            plan_tier = st.selectbox(
                "Plan Tier", options=CATEGORY_CHOICES["plan_tier"], key="plan_tier"
            )

        with i2:
            tenure_months = st.slider("Tenure (Months)", min_value=1, max_value=72, key="tenure_months")
            avg_monthly_usage_hrs = st.number_input(
                "Avg Monthly Usage (Hrs)", min_value=0.0, max_value=300.0, step=0.5, key="avg_monthly_usage_hrs"
            )
            late_payments_12m = st.number_input(
                "Late Payments (last 12m)", min_value=0, max_value=24, key="late_payments_12m"
            )
            satisfaction_score = st.slider(
                "Satisfaction Score (1–5)", min_value=1.0, max_value=5.0, step=0.1, key="satisfaction_score"
            )
            payment_method = st.selectbox(
                "Payment Method", options=CATEGORY_CHOICES["payment_method"], key="payment_method"
            )
            region = st.selectbox("Region", options=CATEGORY_CHOICES["region"], key="region")
            tech_support = st.selectbox(
                "Tech Support", options=CATEGORY_CHOICES["tech_support"], key="tech_support"
            )

    customer_payload = {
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
    }

    result = predictor.predict(customer_payload)
    clv = result["regression"]["predicted_clv_usd"]
    segment = result["regression"]["value_segment"]
    prob = result["classification"]["churn_probability"]
    label = result["classification"]["label"]
    threshold = result["classification"]["decision_threshold"]
    tier = result["classification"]["risk_tier"]
    rar = result["revenue_at_risk_usd"]

    with col_results:
        st.subheader("Dual-Task Predictions")

        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Regression — Predicted Lifetime Value (CLV)</div>
              <div class="metric-value">${clv:,.2f}</div>
              <div class="metric-sub">Value Segment: <strong>{segment}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Classification — Churn Probability</div>
              <div class="metric-value">
                {prob * 100:.1f}%
                <span class="tier-pill tier-{tier}">{tier} Risk</span>
              </div>
              <div class="metric-sub">
                Decision: <strong>{label}</strong> (threshold <code>{threshold:.2f}</code>)
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(prob, 0.0), 1.0))

        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Expected Revenue at Risk</div>
              <div class="metric-value">${rar:,.2f}</div>
              <div class="metric-sub">Calculated as CLV × P(Churn)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="action-callout"><strong>Recommended Action:</strong> {result["recommended_action"]}</div>',
            unsafe_allow_html=True,
        )

# --- Tab 2: Model Benchmarks & Plots ---
with tab_models:
    if not metrics:
        st.warning("Evaluation metrics JSON not found. Run `python -m churnvalue.train` to generate.")
    else:
        st.subheader("Regression Leaderboard — Customer Lifetime Value (USD)")
        reg_df = pd.DataFrame(metrics["regression"]["leaderboard"])
        reg_cols = [c for c in ["model", "cv_r2_mean", "cv_r2_std", "test_r2", "test_rmse", "test_mae", "test_mape_pct"] if c in reg_df.columns]
        st.dataframe(reg_df[reg_cols], width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        if (FIGURES_DIR / "regression_comparison.png").exists():
            p1.image(str(FIGURES_DIR / "regression_comparison.png"), width="stretch")
        if (FIGURES_DIR / "regression_diagnostics.png").exists():
            p2.image(str(FIGURES_DIR / "regression_diagnostics.png"), width="stretch")

        st.divider()
        st.subheader("Classification Leaderboard — Customer Churn Prediction")
        clf_df = pd.DataFrame(metrics["classification"]["leaderboard"])
        clf_cols = [
            c
            for c in [
                "model",
                "cv_roc_auc_mean",
                "test_roc_auc",
                "test_pr_auc",
                "test_f1",
                "test_precision",
                "test_recall",
                "test_accuracy",
            ]
            if c in clf_df.columns
        ]
        st.dataframe(clf_df[clf_cols], width="stretch", hide_index=True)

        opt_m = metrics["classification"]["best_metrics_optimal_threshold"]
        opt_t = metrics["classification"]["optimal_f1_threshold"]
        st.info(
            f"**Optimal F1 Threshold (`t = {opt_t:.2f}`)** on **{metrics['classification']['best_model']}**: "
            f"F1 = `{opt_m['test_f1']:.4f}` · Precision = `{opt_m['test_precision']:.4f}` · "
            f"Recall = `{opt_m['test_recall']:.4f}` · Accuracy = `{opt_m['test_accuracy']:.2%}`"
        )

        c1, c2 = st.columns(2)
        if (FIGURES_DIR / "classification_roc_pr.png").exists():
            c1.image(str(FIGURES_DIR / "classification_roc_pr.png"), width="stretch")
        if (FIGURES_DIR / "classification_confusion_matrix.png").exists():
            c2.image(str(FIGURES_DIR / "classification_confusion_matrix.png"), width="stretch")

        st.divider()
        st.subheader("Permutation Feature Importance — Both Tasks")
        if (FIGURES_DIR / "feature_importance.png").exists():
            st.image(str(FIGURES_DIR / "feature_importance.png"), width="stretch")

# --- Tab 3: Dataset & EDA ---
with tab_data:
    df = load_dataset()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows", f"{len(df):,}")
    k2.metric("Churn Rate", f"{df['churn'].mean():.2%}")
    k3.metric("Mean CLV", f"${df['customer_lifetime_value'].mean():,.2f}")
    k4.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")

    if (FIGURES_DIR / "eda_overview.png").exists():
        st.image(str(FIGURES_DIR / "eda_overview.png"), width="stretch")

    st.subheader("Interactive Data Preview")
    f1, f2, f3 = st.columns(3)
    sel_contracts = f1.multiselect(
        "Contract Type",
        options=sorted(df["contract_type"].dropna().unique()),
        default=sorted(df["contract_type"].dropna().unique()),
    )
    sel_plans = f2.multiselect(
        "Plan Tier",
        options=sorted(df["plan_tier"].dropna().unique()),
        default=sorted(df["plan_tier"].dropna().unique()),
    )
    churn_filter = f3.selectbox("Churn Status", ["All", "Retained (0)", "Churned (1)"])

    filtered = df[df["contract_type"].isin(sel_contracts) & df["plan_tier"].isin(sel_plans)]
    if churn_filter == "Retained (0)":
        filtered = filtered[filtered["churn"] == 0]
    elif churn_filter == "Churned (1)":
        filtered = filtered[filtered["churn"] == 1]

    st.caption(f"Showing {min(len(filtered), 200):,} of {len(filtered):,} matching rows")
    st.dataframe(filtered.head(200), width="stretch", hide_index=True)

    st.download_button(
        label="Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="churnvalue_filtered.csv",
        mime="text/csv",
    )
