"""Visualization and diagnostic reporting for Regression and Classification tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from churnvalue.config import (
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    RANDOM_STATE,
    REGRESSION_TARGET,
)

# Clean, modern palette readable on both light and dark GitHub backgrounds
PRIMARY = "#2563EB"
SECONDARY = "#0EA5E9"
ACCENT = "#10B981"
WARNING = "#F59E0B"
DANGER = "#EF4444"
SLATE = "#334155"
MUTED = "#64748B"


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelcolor": SLATE,
            "axes.titlecolor": "#0F172A",
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
        }
    )


def plot_eda_overview(df: pd.DataFrame, output_path: Path) -> None:
    """Create a 2x2 EDA overview showing both targets and key feature relationships."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.suptitle(
        "Customer Dataset — Exploratory Data Analysis",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )

    # 1. CLV distribution by churn status
    ax = axes[0, 0]
    sns.histplot(
        data=df,
        x=REGRESSION_TARGET,
        hue=CLASSIFICATION_TARGET,
        bins=38,
        kde=True,
        palette={0: PRIMARY, 1: DANGER},
        alpha=0.55,
        ax=ax,
    )
    ax.set_title("Customer Lifetime Value Distribution")
    ax.set_xlabel("Customer Lifetime Value (USD)")
    ax.set_ylabel("Count")
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=PRIMARY, alpha=0.65),
            plt.Rectangle((0, 0), 1, 1, color=DANGER, alpha=0.65),
        ],
        labels=["No (0) — Retained", "Yes (1) — Churned"],
        title="Churned",
    )

    # 2. Churn rate by contract type
    ax = axes[0, 1]
    order = ["Month-to-month", "One year", "Two year"]
    churn_by_contract = (
        df.groupby("contract_type")[CLASSIFICATION_TARGET]
        .mean()
        .reindex(order)
        .mul(100)
    )
    bars = ax.bar(
        churn_by_contract.index,
        churn_by_contract.values,
        color=[DANGER, WARNING, ACCENT],
        width=0.58,
        edgecolor="#FFFFFF",
    )
    ax.set_title("Churn Rate by Contract Type")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, max(churn_by_contract.values) * 1.25)
    for bar, val in zip(bars, churn_by_contract.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            fontweight="bold",
            color=SLATE,
        )

    # 3. Monthly charges vs CLV colored by churn
    ax = axes[1, 0]
    sample = df.sample(min(len(df), 1200), random_state=RANDOM_STATE)
    scatter = ax.scatter(
        sample["monthly_charges"],
        sample[REGRESSION_TARGET],
        c=sample[CLASSIFICATION_TARGET],
        cmap="coolwarm",
        alpha=0.55,
        s=22,
        edgecolors="none",
    )
    ax.set_title("Monthly Charges vs. Lifetime Value")
    ax.set_xlabel("Monthly Charges (USD)")
    ax.set_ylabel("Customer Lifetime Value (USD)")
    handles, _ = scatter.legend_elements()
    ax.legend(handles, ["Retained (0)", "Churned (1)"], title="Status", loc="upper left")

    # 4. Numeric correlation heatmap
    ax = axes[1, 1]
    corr_cols = [
        "tenure_months",
        "monthly_charges",
        "avg_monthly_usage_hrs",
        "support_tickets_6m",
        "late_payments_12m",
        "satisfaction_score",
        "days_since_last_login",
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET,
    ]
    short_names = [
        "tenure",
        "charges",
        "usage_hrs",
        "tickets",
        "late_pay",
        "satisf.",
        "inactive_d",
        "CLV",
        "churn",
    ]
    corr = df[corr_cols].corr()
    corr.index = short_names
    corr.columns = short_names
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.78},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Feature & Target Correlations")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_regression_comparison(
    results: list[dict[str, Any]], output_path: Path
) -> None:
    """Compare regression models on CV R² and Test RMSE."""
    _apply_style()
    names = [r["model"] for r in results]
    r2_vals = [r["cv_r2_mean"] for r in results]
    rmse_vals = [r["test_rmse"] for r in results]
    y_pos = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(
        "Regression Model Benchmark — Customer Lifetime Value",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )

    colors_r2 = [ACCENT if i == 0 else PRIMARY for i in range(len(names))]
    bars1 = ax1.barh(y_pos, r2_vals, color=colors_r2, height=0.58)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("5-Fold CV R² Score (higher is better)")
    ax1.set_title("Cross-Validated R²")
    ax1.set_xlim(min(r2_vals) - 0.05, 1.02)
    for bar, val in zip(bars1, r2_vals):
        ax1.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    colors_rmse = [ACCENT if i == 0 else SECONDARY for i in range(len(names))]
    bars2 = ax2.barh(y_pos, rmse_vals, color=colors_rmse, height=0.58)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlabel("Holdout Test RMSE in USD (lower is better)")
    ax2.set_title("Test RMSE")
    ax2.set_xlim(0, max(rmse_vals) * 1.18)
    for bar, val in zip(bars2, rmse_vals):
        ax2.text(val + max(rmse_vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"${val:,.0f}", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    r2: float,
    rmse: float,
    mae: float,
    output_path: Path,
) -> None:
    """Plot Actual vs Predicted values and Residual distribution for best regressor."""
    _apply_style()
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(
        f"Best Regressor Diagnostics — {model_name}",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )

    # Actual vs Predicted
    ax1.scatter(y_true, y_pred, alpha=0.45, s=22, color=PRIMARY, edgecolors="none")
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    ax1.plot([low, high], [low, high], "--", color=DANGER, linewidth=1.8, label="Ideal Fit (y = ŷ)")
    ax1.set_xlabel("Actual CLV (USD)")
    ax1.set_ylabel("Predicted CLV (USD)")
    ax1.set_title("Actual vs. Predicted CLV")
    ax1.legend(loc="upper left")
    ax1.text(
        0.96,
        0.06,
        f"R² = {r2:.4f}\nRMSE = ${rmse:,.0f}\nMAE = ${mae:,.0f}",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#CBD5E1"),
    )

    # Residual distribution
    sns.histplot(residuals, bins=40, kde=True, color=SECONDARY, alpha=0.65, ax=ax2)
    ax2.axvline(0, color=DANGER, linestyle="--", linewidth=1.6, label="Zero Error")
    ax2.set_xlabel("Residual (Actual − Predicted, USD)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Error Distribution")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_classification_comparison(
    results: list[dict[str, Any]], output_path: Path
) -> None:
    """Grouped bar chart comparing classifiers across ROC-AUC, PR-AUC, F1, and Recall."""
    _apply_style()
    names = [r["model"] for r in results]
    metrics = ["test_roc_auc", "test_pr_auc", "test_f1", "test_recall"]
    labels = ["ROC-AUC", "PR-AUC", "F1 Score", "Recall"]
    colors = [PRIMARY, SECONDARY, ACCENT, WARNING]

    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [r[metric] for r in results]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, edgecolor="#FFFFFF")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (Holdout Test Set)")
    ax.set_title("Classification Model Benchmark — Customer Churn Prediction", fontsize=14, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_classification_roc_pr(
    roc_pr_data: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot ROC and Precision-Recall curves for all evaluated classifiers."""
    _apply_style()
    palette = [ACCENT, PRIMARY, WARNING, DANGER, SECONDARY]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(
        "Churn Classifiers — ROC & Precision-Recall Curves",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )

    baseline = None
    for idx, (name, (y_true, y_prob)) in enumerate(roc_pr_data.items()):
        color = palette[idx % len(palette)]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax1.plot(fpr, tpr, lw=2.1, color=color, label=f"{name} (AUC = {roc_auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall, precision)
        ax2.plot(recall, precision, lw=2.1, color=color, label=f"{name} (AP = {pr_auc:.3f})")
        baseline = float(np.mean(y_true))

    ax1.plot([0, 1], [0, 1], linestyle="--", color=MUTED, lw=1.4, label="Random Baseline")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend(loc="lower right", fontsize=8.8)

    if baseline is not None:
        ax2.axhline(baseline, linestyle="--", color=MUTED, lw=1.4, label=f"No-Skill ({baseline:.2f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend(loc="lower left", fontsize=8.8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot confusion matrix and probability separation histogram for best classifier."""
    _apply_style()
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle(
        f"Best Classifier Evaluation — {model_name} (threshold = {threshold:.2f})",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )

    labels = np.array(
        [
            [f"{cm[0, 0]}\n({cm[0, 0] / cm[0].sum():.1%})", f"{cm[0, 1]}\n({cm[0, 1] / cm[0].sum():.1%})"],
            [f"{cm[1, 0]}\n({cm[1, 0] / cm[1].sum():.1%})", f"{cm[1, 1]}\n({cm[1, 1] / cm[1].sum():.1%})"],
        ]
    )
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted Stay", "Predicted Churn"],
        yticklabels=["Actual Stay", "Actual Churn"],
        annot_kws={"size": 11.5, "fontweight": "bold"},
        ax=ax1,
    )
    ax1.set_title("Confusion Matrix")

    sns.histplot(y_prob[y_true == 0], bins=30, stat="density", kde=True, color=PRIMARY, alpha=0.5, label="Actual Stay (0)", ax=ax2)
    sns.histplot(y_prob[y_true == 1], bins=30, stat="density", kde=True, color=DANGER, alpha=0.5, label="Actual Churn (1)", ax=ax2)
    ax2.axvline(threshold, color="#0F172A", linestyle="--", lw=1.8, label=f"Threshold ({threshold:.2f})")
    ax2.set_xlabel("Predicted Churn Probability")
    ax2.set_ylabel("Density")
    ax2.set_title("Predicted Probability Separation")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    reg_model,
    clf_model,
    X_test: pd.DataFrame,
    y_reg_test: np.ndarray,
    y_clf_test: np.ndarray,
    output_path: Path,
) -> None:
    """Compute and plot side-by-side permutation feature importance for both tasks."""
    _apply_style()

    reg_imp = permutation_importance(
        reg_model,
        X_test[FEATURE_COLUMNS],
        y_reg_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=-1,
    )
    clf_imp = permutation_importance(
        clf_model,
        X_test[FEATURE_COLUMNS],
        y_clf_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )

    reg_series = pd.Series(reg_imp.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=True)
    clf_series = pd.Series(clf_imp.importances_mean, index=FEATURE_COLUMNS).sort_values(ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    fig.suptitle(
        "Permutation Feature Importance — Regression vs. Classification",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )

    ax1.barh(reg_series.index, reg_series.values, color=PRIMARY, height=0.65)
    ax1.set_title("CLV Regression Drivers (Δ R²)")
    ax1.set_xlabel("Mean Importance Decrease (R²)")

    ax2.barh(clf_series.index, clf_series.values, color=DANGER, height=0.65)
    ax2.set_title("Churn Classification Drivers (Δ ROC-AUC)")
    ax2.set_xlabel("Mean Importance Decrease (ROC-AUC)")

    plt.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_reg_test: np.ndarray,
    y_clf_test: np.ndarray,
    reg_results: list[dict[str, Any]],
    clf_results: list[dict[str, Any]],
    best_reg_model,
    best_clf_model,
    best_reg_name: str,
    best_clf_name: str,
    best_clf_threshold: float,
    roc_pr_data: dict[str, tuple[np.ndarray, np.ndarray]],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save all project evaluation figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    y_reg_pred = best_reg_model.predict(X_test[FEATURE_COLUMNS])
    y_clf_prob = best_clf_model.predict_proba(X_test[FEATURE_COLUMNS])[:, 1]
    best_reg_metrics = reg_results[0]

    paths = [
        figures_dir / "eda_overview.png",
        figures_dir / "regression_comparison.png",
        figures_dir / "regression_diagnostics.png",
        figures_dir / "classification_comparison.png",
        figures_dir / "classification_roc_pr.png",
        figures_dir / "classification_confusion_matrix.png",
        figures_dir / "feature_importance.png",
    ]

    plot_eda_overview(df, paths[0])
    plot_regression_comparison(reg_results, paths[1])
    plot_regression_diagnostics(
        y_true=np.asarray(y_reg_test),
        y_pred=np.asarray(y_reg_pred),
        model_name=best_reg_name,
        r2=best_reg_metrics["test_r2"],
        rmse=best_reg_metrics["test_rmse"],
        mae=best_reg_metrics["test_mae"],
        output_path=paths[2],
    )
    plot_classification_comparison(clf_results, paths[3])
    plot_classification_roc_pr(roc_pr_data, paths[4])
    plot_confusion_and_probs(
        y_true=np.asarray(y_clf_test),
        y_prob=np.asarray(y_clf_prob),
        threshold=best_clf_threshold,
        model_name=best_clf_name,
        output_path=paths[5],
    )
    plot_feature_importance(
        reg_model=best_reg_model,
        clf_model=best_clf_model,
        X_test=X_test,
        y_reg_test=np.asarray(y_reg_test),
        y_clf_test=np.asarray(y_clf_test),
        output_path=paths[6],
    )

    return paths
