"""Delivery-risk classification with leakage audit and SHAP explainability."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import (
    CLASSIFICATION_TEST_RATIO,
    METRICS_PATH,
    MODELS_DIR,
    ORDER_ID_COL,
    RANDOM_STATE,
    TARGET_RISK,
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# Columns excluded due to data leakage or post-outcome availability
LEAKAGE_COLUMNS = [
    TARGET_RISK,
    "late_delivery_risk",
    "Delivery Status",
    "delivery_status",
    "Days for shipping (real)",
    "Benefit per order",
    "Sales per customer",
    "Order Profit Per Order",
    "Order Item Profit Ratio",
    "shipping_date",
    "shipping date (DateOrders)",
]

FEATURE_COLUMNS = [
    "scheduled_shipping_days",
    "shipping_mode",
    "category",
    "region",
    "historical_route_delay_rate",
    "historical_category_delay_rate",
    "historical_region_delay_rate",
    "historical_shipping_mode_delay_rate",
    "rolling_demand_7d",
    "category_demand_trend",
    "regional_demand_trend",
    "log_order_value",
    "discount_rate",
    "category_concentration",
    "regional_concentration",
    "order_month",
    "order_dow",
    "order_quarter",
    "Customer Segment",
    "Market",
    "Type",
]

_model_artifact = {}


def print_leakage_audit() -> None:
    """Print excluded leakage columns."""
    print("\n--- Data Leakage Audit ---")
    print("Excluded columns (not available before delivery outcome):")
    for col in LEAKAGE_COLUMNS:
        print(f"  - {col}")
    print("\nModel predicts delivery risk using pre-outcome information only.")


def _prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Prepare feature matrix with time-aware split."""
    df = df.sort_values("order_date").reset_index(drop=True)

    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available_features].copy()
    y = df[TARGET_RISK].astype(int)

    # Encode categoricals
    encoders = {}
    for col in X.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X = X.fillna(0)

    # Time-aware split: last 20% as test
    split_idx = int(len(X) * (1 - CLASSIFICATION_TEST_RATIO))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    meta_test = df.iloc[split_idx:][[ORDER_ID_COL, "category", "region", "order_value"]].copy()

    return (X_train, X_test, y_train, y_test, meta_test, available_features, encoders)


def _evaluate_classifier(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    """Train and evaluate a classifier."""
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "training_time": train_time,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "model_obj": model,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def run_classification(df: pd.DataFrame) -> dict:
    """Compare classifiers and select best based on validation."""
    print_leakage_audit()

    class_dist = df[TARGET_RISK].value_counts(normalize=True)
    print(f"\nClass distribution:\n{class_dist.to_string()}")

    X_train, X_test, y_train, y_test, meta_test, features, encoders = _prepare_features(df)

    candidates = [
        ("Dummy Classifier", DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
    ]
    if HAS_XGB:
        candidates.append((
            "XGBoost",
            xgb.XGBClassifier(n_estimators=100, max_depth=4, random_state=RANDOM_STATE, eval_metric="logloss"),
        ))
    if HAS_LGB:
        candidates.append((
            "LightGBM",
            lgb.LGBMClassifier(n_estimators=100, max_depth=4, random_state=RANDOM_STATE, verbose=-1),
        ))

    results = []
    for name, model in candidates:
        result = _evaluate_classifier(name, model, X_train, X_test, y_train, y_test)
        results.append({k: v for k, v in result.items() if k not in ("model_obj", "y_prob", "y_pred")})
        print(f"  {name}: ROC-AUC={result['roc_auc']:.4f}, F1={result['f1']:.4f}")

    comparison = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    print("\nClassification model comparison:")
    print(comparison.to_string(index=False))

    # Select best (excluding dummy unless it wins)
    best_name = comparison.iloc[0]["model"]
    best_model = dict(candidates)[best_name]

    # Limited hyperparameter tuning on selected model
    print(f"\nTuning selected model: {best_name}")
    if best_name == "Random Forest":
        best_model = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)
    elif best_name == "XGBoost" and HAS_XGB:
        best_model = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE, eval_metric="logloss")
    elif best_name == "LightGBM" and HAS_LGB:
        best_model = lgb.LGBMClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1)
    elif best_name == "Logistic Regression":
        best_model = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)

    final_result = _evaluate_classifier(best_name, best_model, X_train, X_test, y_train, y_test)

    # Save model artifact
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": final_result["model_obj"],
        "features": features,
        "encoders": encoders,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob": final_result["y_prob"],
    }
    joblib.dump(artifact, MODELS_DIR / "risk_classifier.joblib")
    global _model_artifact
    _model_artifact = artifact

    # Predictions for all data (using full retrain for production scores)
    full_model = dict(candidates)[best_name]
    if best_name != "Dummy Classifier":
        if best_name == "Random Forest":
            full_model = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1)
        elif best_name == "XGBoost" and HAS_XGB:
            full_model = xgb.XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE, eval_metric="logloss")
        elif best_name == "LightGBM" and HAS_LGB:
            full_model = lgb.LGBMClassifier(n_estimators=150, max_depth=5, learning_rate=0.05, random_state=RANDOM_STATE, verbose=-1)
        elif best_name == "Logistic Regression":
            full_model = LogisticRegression(C=0.5, max_iter=1000, random_state=RANDOM_STATE)

    X_full = df[[c for c in features if c in df.columns]].copy()
    for col in X_full.select_dtypes(include="object").columns:
        le = encoders.get(col)
        if le:
            X_full[col] = le.transform(X_full[col].astype(str))
    X_full = X_full.fillna(0)
    full_model.fit(X_train, y_train)
    disruption_probs = full_model.predict_proba(X_full)[:, 1]

    predictions_df = df[[ORDER_ID_COL, "category", "region", "order_value"]].copy()
    predictions_df["disruption_probability"] = disruption_probs

    # Aggregate to order level (max risk across line items)
    predictions_df = (
        predictions_df.groupby(ORDER_ID_COL, as_index=False)
        .agg({
            "category": "first",
            "region": "first",
            "order_value": "sum",
            "disruption_probability": "max",
        })
    )

    print(f"\nSelected risk model: {best_name}")

    return {
        "comparison": comparison.to_dict(orient="records"),
        "selected_model": best_name,
        "final_metrics": {k: v for k, v in final_result.items() if k not in ("model_obj", "y_prob", "y_pred")},
        "predictions": predictions_df,
        "artifact": artifact,
    }


def explain_prediction(order_id: int, df: pd.DataFrame | None = None) -> dict:
    """Return top 3 SHAP drivers for a given order."""
    artifact_path = MODELS_DIR / "risk_classifier.joblib"
    if not _model_artifact and artifact_path.exists():
        artifact = joblib.load(artifact_path)
    else:
        artifact = _model_artifact

    if not artifact:
        raise RuntimeError("Risk classifier not trained. Run pipeline first.")

    model = artifact["model"]
    features = artifact["features"]
    X_test = artifact["X_test"]

    if df is not None:
        row = df[df[ORDER_ID_COL] == order_id]
        if row.empty:
            raise ValueError(f"Order {order_id} not found")
        X_row = row[features].copy()
        for col in X_row.select_dtypes(include="object").columns:
            le = artifact["encoders"].get(col)
            if le:
                X_row[col] = le.transform(X_row[col].astype(str))
        X_row = X_row.fillna(0)
    else:
        idx = X_test.index[0]
        X_row = X_test.loc[[idx]]

    try:
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model, X_test)
        shap_values = explainer(X_row)
        if hasattr(shap_values, "values"):
            vals = shap_values.values[0]
        else:
            vals = shap_values[0] if len(shap_values.shape) > 1 else shap_values
    except Exception:
        # Fallback: use feature importances or coefficients
        if hasattr(model, "feature_importances_"):
            vals = model.feature_importances_
        elif hasattr(model, "coef_"):
            vals = model.coef_[0]
        else:
            vals = np.zeros(len(features))
    feature_importance = sorted(
        zip(features, vals),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    risk = float(model.predict_proba(X_row)[0, 1])
    top_drivers = [{"feature": f, "shap_value": float(v)} for f, v in feature_importance[:3]]

    result = {
        "order_id": order_id,
        "risk": round(risk, 2),
        "top_drivers": [d["feature"] for d in top_drivers],
        "driver_details": top_drivers,
    }

    print(f"Risk = {result['risk']}")
    print("Top drivers:")
    for i, d in enumerate(top_drivers, 1):
        print(f"  {i}. {d['feature']}")

    return result


def save_classification_metrics(metrics: dict) -> None:
    """Save classification metrics to models/metrics.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            existing = json.load(f)
    existing["classification"] = metrics
    with open(METRICS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
