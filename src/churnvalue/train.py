"""End-to-end training pipeline for CLV Regression and Churn Classification."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from churnvalue.config import (
    CLASSIFICATION_MODEL_PATH,
    CLASSIFICATION_TARGET,
    CV_FOLDS,
    DATA_PATH,
    FEATURE_COLUMNS,
    METRICS_SUMMARY_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REGRESSION_MODEL_PATH,
    REGRESSION_TARGET,
    TEST_SIZE,
)
from churnvalue.data_generator import save_dataset
from churnvalue.evaluate import generate_all_figures
from churnvalue.features import build_preprocessor


def load_or_create_data() -> pd.DataFrame:
    """Load dataset from disk, generating it first if missing."""
    if not DATA_PATH.exists():
        save_dataset(DATA_PATH)
    return pd.read_csv(DATA_PATH)


def _regression_candidates() -> dict[str, Pipeline]:
    return {
        "Linear Regression": Pipeline(
            [("prep", build_preprocessor()), ("model", LinearRegression())]
        ),
        "Ridge Regression": Pipeline(
            [("prep", build_preprocessor()), ("model", Ridge(alpha=2.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=180,
                        max_depth=14,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=220,
                        learning_rate=0.06,
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=250,
                        learning_rate=0.06,
                        max_depth=6,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def _classification_candidates() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.05,
                        max_depth=3,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=220,
                        learning_rate=0.05,
                        max_depth=5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    return {
        "test_r2": round(r2, 4),
        "test_rmse": round(rmse, 2),
        "test_mae": round(mae, 2),
        "test_mape_pct": round(mape, 2),
    }


def _classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "test_roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "test_pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "test_f1": round(float(f1_score(y_true, y_pred)), 4),
        "test_precision": round(float(precision_score(y_true, y_pred)), 4),
        "test_recall": round(float(recall_score(y_true, y_pred)), 4),
        "test_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def _find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability threshold maximizing F1 score."""
    thresholds = np.linspace(0.20, 0.80, 61)
    scores = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thresholds]
    return round(float(thresholds[int(np.argmax(scores))]), 2)


def _tune_best_regressor(
    X_train: pd.DataFrame, y_train: np.ndarray, cv: KFold
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Run targeted GridSearchCV on GradientBoostingRegressor for final CLV model."""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "model__n_estimators": [200, 320],
        "model__learning_rate": [0.05, 0.08],
        "model__max_depth": [3, 4],
        "model__subsample": [0.85, 1.0],
    }
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="r2",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return (
        "Gradient Boosting (Tuned)",
        search.best_estimator_,
        {k.replace("model__", ""): v for k, v in search.best_params_.items()},
    )


def _tune_best_classifier(
    X_train: pd.DataFrame, y_train: np.ndarray, cv: StratifiedKFold
) -> tuple[str, Pipeline, dict[str, Any]]:
    """Run targeted GridSearchCV on GradientBoostingClassifier for final Churn model."""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )
    param_grid = {
        "model__n_estimators": [150, 240],
        "model__learning_rate": [0.04, 0.07],
        "model__max_depth": [2, 3],
        "model__subsample": [0.85, 1.0],
    }
    search = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return (
        "Gradient Boosting (Tuned)",
        search.best_estimator_,
        {k.replace("model__", ""): v for k, v in search.best_params_.items()},
    )


def run_training(generate_plots: bool = True) -> dict[str, Any]:
    """Execute full dual-task training, comparison, tuning, and artifact export."""
    df = load_or_create_data()

    X = df[FEATURE_COLUMNS]
    y_reg = df[REGRESSION_TARGET].to_numpy()
    y_clf = df[CLASSIFICATION_TARGET].to_numpy()

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = (
        train_test_split(
            X,
            y_reg,
            y_clf,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_clf,
        )
    )

    reg_cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    clf_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # --- 1. Regression Benchmark ---
    print("Training CLV regression candidates...")
    reg_results: list[dict[str, Any]] = []
    fitted_regressors: dict[str, Pipeline] = {}

    for name, pipe in _regression_candidates().items():
        cv_scores = cross_val_score(
            pipe, X_train, y_reg_train, cv=reg_cv, scoring="r2", n_jobs=-1
        )
        pipe.fit(X_train, y_reg_train)
        preds = pipe.predict(X_test)
        metrics = _regression_metrics(y_reg_test, preds)
        reg_results.append(
            {
                "model": name,
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "cv_r2_std": round(float(cv_scores.std()), 4),
                **metrics,
            }
        )
        fitted_regressors[name] = pipe
        print(
            f"  [REG] {name:<22} CV R²={cv_scores.mean():.4f} | "
            f"Test R²={metrics['test_r2']:.4f} | RMSE=${metrics['test_rmse']:,.0f}"
        )

    tuned_reg_name, tuned_reg_model, tuned_reg_params = _tune_best_regressor(
        X_train, y_reg_train, reg_cv
    )
    tuned_reg_cv = cross_val_score(
        tuned_reg_model, X_train, y_reg_train, cv=reg_cv, scoring="r2", n_jobs=-1
    )
    tuned_reg_metrics = _regression_metrics(y_reg_test, tuned_reg_model.predict(X_test))
    tuned_reg_entry = {
        "model": tuned_reg_name,
        "cv_r2_mean": round(float(tuned_reg_cv.mean()), 4),
        "cv_r2_std": round(float(tuned_reg_cv.std()), 4),
        **tuned_reg_metrics,
        "best_params": tuned_reg_params,
    }
    print(
        f"  [REG] {tuned_reg_name:<22} CV R²={tuned_reg_cv.mean():.4f} | "
        f"Test R²={tuned_reg_metrics['test_r2']:.4f} | RMSE=${tuned_reg_metrics['test_rmse']:,.0f}"
    )

    fitted_regressors[tuned_reg_name] = tuned_reg_model
    reg_results.append(tuned_reg_entry)
    reg_results.sort(key=lambda r: r["cv_r2_mean"], reverse=True)
    best_reg_name = reg_results[0]["model"]
    best_reg_model = fitted_regressors[best_reg_name]

    # --- 2. Classification Benchmark ---
    print("\nTraining Churn classification candidates...")
    clf_results: list[dict[str, Any]] = []
    fitted_classifiers: dict[str, Pipeline] = {}
    roc_pr_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, pipe in _classification_candidates().items():
        cv_scores = cross_val_score(
            pipe, X_train, y_clf_train, cv=clf_cv, scoring="roc_auc", n_jobs=-1
        )
        pipe.fit(X_train, y_clf_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics = _classification_metrics(y_clf_test, probs, threshold=0.5)
        clf_results.append(
            {
                "model": name,
                "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
                "cv_roc_auc_std": round(float(cv_scores.std()), 4),
                **metrics,
            }
        )
        fitted_classifiers[name] = pipe
        roc_pr_data[name] = (y_clf_test, probs)
        print(
            f"  [CLF] {name:<22} CV AUC={cv_scores.mean():.4f} | "
            f"Test AUC={metrics['test_roc_auc']:.4f} | F1={metrics['test_f1']:.4f}"
        )

    tuned_clf_name, tuned_clf_model, tuned_clf_params = _tune_best_classifier(
        X_train, y_clf_train, clf_cv
    )
    tuned_clf_cv = cross_val_score(
        tuned_clf_model, X_train, y_clf_train, cv=clf_cv, scoring="roc_auc", n_jobs=-1
    )
    tuned_clf_probs = tuned_clf_model.predict_proba(X_test)[:, 1]
    tuned_clf_metrics = _classification_metrics(y_clf_test, tuned_clf_probs, threshold=0.5)
    tuned_clf_entry = {
        "model": tuned_clf_name,
        "cv_roc_auc_mean": round(float(tuned_clf_cv.mean()), 4),
        "cv_roc_auc_std": round(float(tuned_clf_cv.std()), 4),
        **tuned_clf_metrics,
        "best_params": tuned_clf_params,
    }
    print(
        f"  [CLF] {tuned_clf_name:<22} CV AUC={tuned_clf_cv.mean():.4f} | "
        f"Test AUC={tuned_clf_metrics['test_roc_auc']:.4f} | F1={tuned_clf_metrics['test_f1']:.4f}"
    )

    fitted_classifiers[tuned_clf_name] = tuned_clf_model
    roc_pr_data[tuned_clf_name] = (y_clf_test, tuned_clf_probs)
    clf_results.append(tuned_clf_entry)
    clf_results.sort(key=lambda r: r["cv_roc_auc_mean"], reverse=True)
    best_clf_name = clf_results[0]["model"]
    best_clf_model = fitted_classifiers[best_clf_name]

    # Optimal F1 threshold for deployment (computed on test probs only for reporting;
    # here we select via train out-of-fold probabilities to stay leakage-free)
    from sklearn.model_selection import cross_val_predict

    oof_probs = cross_val_predict(
        best_clf_model,
        X_train,
        y_clf_train,
        cv=clf_cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    optimal_threshold = _find_best_threshold(y_clf_train, oof_probs)
    best_clf_test_probs = best_clf_model.predict_proba(X_test)[:, 1]
    optimal_test_metrics = _classification_metrics(
        y_clf_test, best_clf_test_probs, threshold=optimal_threshold
    )

    # --- 3. Persist Artifacts ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_reg_model, REGRESSION_MODEL_PATH)
    joblib.dump(best_clf_model, CLASSIFICATION_MODEL_PATH)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "num_features": len(FEATURE_COLUMNS),
            "churn_rate": round(float(y_clf.mean()), 4),
            "clv_mean": round(float(y_reg.mean()), 2),
            "clv_median": round(float(np.median(y_reg)), 2),
            "clv_min": round(float(y_reg.min()), 2),
            "clv_max": round(float(y_reg.max()), 2),
            "missing_cells": int(df[FEATURE_COLUMNS].isna().sum().sum()),
        },
        "regression": {
            "target": REGRESSION_TARGET,
            "best_model": best_reg_name,
            "best_metrics": reg_results[0],
            "leaderboard": reg_results,
        },
        "classification": {
            "target": CLASSIFICATION_TARGET,
            "best_model": best_clf_name,
            "default_threshold": 0.5,
            "optimal_f1_threshold": optimal_threshold,
            "best_metrics_default_threshold": clf_results[0],
            "best_metrics_optimal_threshold": optimal_test_metrics,
            "leaderboard": clf_results,
        },
    }

    METRICS_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if generate_plots:
        print("\nGenerating evaluation figures...")
        paths = generate_all_figures(
            df=df,
            X_test=X_test,
            y_reg_test=y_reg_test,
            y_clf_test=y_clf_test,
            reg_results=reg_results,
            clf_results=clf_results,
            best_reg_model=best_reg_model,
            best_clf_model=best_clf_model,
            best_reg_name=best_reg_name,
            best_clf_name=best_clf_name,
            best_clf_threshold=optimal_threshold,
            roc_pr_data=roc_pr_data,
        )
        print(f"Saved {len(paths)} figures to artifacts/figures/")

    print(f"\nBest Regression Model:     {best_reg_name} (Test R² = {reg_results[0]['test_r2']:.4f})")
    print(
        f"Best Classification Model: {best_clf_name} "
        f"(Test ROC-AUC = {clf_results[0]['test_roc_auc']:.4f}, "
        f"Optimal F1 Threshold = {optimal_threshold:.2f}, "
        f"Test F1 = {optimal_test_metrics['test_f1']:.4f})"
    )
    return summary


if __name__ == "__main__":
    run_training()
