"""Demand and revenue forecasting with model comparison."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    FORECAST_MIN_OBS,
    FORECAST_TEST_WEEKS,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def _smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denom = (np.abs(actual) + np.abs(predicted)) / 2
    mask = denom > 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / denom[mask]) * 100)


def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    mask = actual != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _evaluate(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": _mape(actual, predicted),
        "smape": _smape(actual, predicted),
    }


def _prepare_weekly_series(
    df: pd.DataFrame,
    value_col: str,
    categories: list[str],
    regions: list[str],
) -> pd.DataFrame:
    """Aggregate to week x category x region."""
    weekly = (
        df.groupby(["year_week", "week_start", "category", "region"])[value_col]
        .sum()
        .reset_index()
        .sort_values("week_start")
    )
    return weekly


def _seasonal_naive_predict(train: pd.Series, test_len: int, season: int = 52) -> np.ndarray:
    """Seasonal naive: use value from same week last season."""
    preds = []
    values = train.values
    for i in range(test_len):
        idx = len(values) - season + i
        if idx >= 0 and idx < len(values):
            preds.append(values[idx])
        elif len(values) > 0:
            preds.append(values[-1])
        else:
            preds.append(0)
    return np.array(preds)


def _build_features(weekly: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Create lag and calendar features for ML models."""
    feat = weekly.copy()
    feat["week_num"] = feat.groupby(["category", "region"]).cumcount()
    for lag in [1, 2, 4, 8, 52]:
        feat[f"lag_{lag}"] = feat.groupby(["category", "region"])[value_col].shift(lag)
    feat["rolling_mean_4"] = (
        feat.groupby(["category", "region"])[value_col]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    )
    feat["month"] = feat["week_start"].dt.month
    feat["quarter"] = feat["week_start"].dt.quarter
    return feat.dropna()


def _forecast_segment(
    segment: pd.DataFrame,
    value_col: str,
    forecast_type: str,
) -> dict | None:
    """Run model comparison for one category-region segment."""
    segment = segment.sort_values("week_start").reset_index(drop=True)
    if len(segment) < FORECAST_MIN_OBS:
        return None

    test_size = min(FORECAST_TEST_WEEKS, max(1, len(segment) // 5))
    train = segment.iloc[:-test_size]
    test = segment.iloc[-test_size:]

    y_train = train[value_col].values
    y_test = test[value_col].values

    results = {}

    # Baseline: Seasonal Naive
    t0 = time.time()
    naive_preds = _seasonal_naive_predict(pd.Series(y_train), len(y_test))
    naive_metrics = _evaluate(y_test, naive_preds)
    naive_metrics["training_time"] = time.time() - t0
    naive_metrics["model"] = "Seasonal Naive"
    results["Seasonal Naive"] = {"metrics": naive_metrics, "predictions": naive_preds}

    # Ridge Regression
    feat_all = _build_features(segment, value_col)
    if len(feat_all) > test_size + 5:
        feat_train = feat_all.iloc[:-test_size]
        feat_test = feat_all.iloc[-test_size:]
        feature_cols = [c for c in feat_train.columns if c.startswith("lag_") or c in ("rolling_mean_4", "month", "quarter")]

        X_tr = feat_train[feature_cols].values
        X_te = feat_test[feature_cols].values
        y_tr = feat_train[value_col].values
        y_te = feat_test[value_col].values

        t0 = time.time()
        ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE)
        ridge.fit(X_tr, y_tr)
        ridge_preds = ridge.predict(X_te)
        ridge_preds = np.clip(ridge_preds, 0, None)
        ridge_metrics = _evaluate(y_te, ridge_preds)
        ridge_metrics["training_time"] = time.time() - t0
        ridge_metrics["model"] = "Ridge Regression"
        results["Ridge Regression"] = {"metrics": ridge_metrics, "predictions": ridge_preds}

        # LightGBM
        if HAS_LGB:
            t0 = time.time()
            lgb_model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
            lgb_model.fit(X_tr, y_tr)
            lgb_preds = lgb_model.predict(X_te)
            lgb_preds = np.clip(lgb_preds, 0, None)
            lgb_metrics = _evaluate(y_te, lgb_preds)
            lgb_metrics["training_time"] = time.time() - t0
            lgb_metrics["model"] = "LightGBM"
            results["LightGBM"] = {"metrics": lgb_metrics, "predictions": lgb_preds}

    # Select best by MAE
    best_model = min(results.keys(), key=lambda m: results[m]["metrics"]["mae"])
    baseline_mae = results["Seasonal Naive"]["metrics"]["mae"]
    best_mae = results[best_model]["metrics"]["mae"]
    improvement = (baseline_mae - best_mae) / baseline_mae * 100 if baseline_mae > 0 else 0

    return {
        "category": segment["category"].iloc[0],
        "region": segment["region"].iloc[0],
        "forecast_type": forecast_type,
        "results": results,
        "selected_model": best_model,
        "baseline_improvement_pct": improvement,
        "test": test,
        "selected_predictions": results[best_model]["predictions"],
    }


def run_forecasting(
    df: pd.DataFrame,
    categories: list[str],
    regions: list[str],
    forecast_type: str = "demand",
) -> dict:
    """Run forecasting for demand or revenue across segments."""
    value_col = "order_quantity" if forecast_type == "demand" else "order_value"
    print(f"\n--- {forecast_type.title()} Forecasting ---")

    weekly = _prepare_weekly_series(df, value_col, categories, regions)
    segment_results = []
    all_forecasts = []

    for cat in categories:
        for reg in regions:
            seg = weekly[(weekly["category"] == cat) & (weekly["region"] == reg)]
            result = _forecast_segment(seg, value_col, forecast_type)
            if result is None:
                # Fallback to category-level
                cat_seg = weekly[weekly["category"] == cat].groupby(
                    ["year_week", "week_start"], as_index=False
                ).agg({value_col: "sum", "category": "first", "region": "first"})
                result = _forecast_segment(cat_seg, value_col, forecast_type)
                if result:
                    result["fallback"] = "category_level"
                    print(f"  {cat}/{reg}: insufficient data, used category-level fallback")
            if result:
                segment_results.append(result)
                test_df = result["test"]
                preds = result["selected_predictions"]
                for i, (_, row) in enumerate(test_df.iterrows()):
                    all_forecasts.append({
                        "forecast_type": forecast_type,
                        "year_week": row["year_week"],
                        "category": row["category"],
                        "region": row["region"],
                        "actual_value": row[value_col],
                        "forecast_value": preds[i],
                        "model_name": result["selected_model"],
                    })

    # Aggregate model comparison across segments
    model_agg: dict[str, list] = {}
    for seg in segment_results:
        for model_name, data in seg["results"].items():
            model_agg.setdefault(model_name, []).append(data["metrics"])

    comparison = []
    for model_name, metrics_list in model_agg.items():
        comparison.append({
            "model": model_name,
            "mae": np.mean([m["mae"] for m in metrics_list]),
            "rmse": np.mean([m["rmse"] for m in metrics_list]),
            "mape": np.mean([m["mape"] for m in metrics_list]),
            "smape": np.mean([m["smape"] for m in metrics_list]),
            "training_time": np.mean([m["training_time"] for m in metrics_list]),
        })

    comparison_df = pd.DataFrame(comparison).sort_values("mae")
    selected = comparison_df.iloc[0]["model"]
    baseline_mae = comparison_df[comparison_df["model"] == "Seasonal Naive"]["mae"].values
    baseline_mae = baseline_mae[0] if len(baseline_mae) else 0
    selected_mae = comparison_df.iloc[0]["mae"]
    improvement = (baseline_mae - selected_mae) / baseline_mae * 100 if baseline_mae > 0 else 0

    print(f"\n{forecast_type.title()} model comparison:")
    print(comparison_df.to_string(index=False))
    print(f"\nSelected {forecast_type} model: {selected} (baseline improvement: {improvement:.1f}%)")

    # Revenue R² if applicable
    r2 = None
    if forecast_type == "revenue" and all_forecasts:
        actuals = [f["actual_value"] for f in all_forecasts]
        preds = [f["forecast_value"] for f in all_forecasts]
        if len(actuals) > 1:
            r2 = float(r2_score(actuals, preds))

    return {
        "forecast_type": forecast_type,
        "comparison": comparison_df.to_dict(orient="records"),
        "selected_model": selected,
        "baseline_improvement_pct": improvement,
        "forecasts": pd.DataFrame(all_forecasts),
        "r2": r2,
    }


def save_forecast_metrics(all_metrics: dict) -> None:
    """Append forecast metrics to models/metrics.json."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            existing = json.load(f)
    existing["forecasting"] = all_metrics
    with open(METRICS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
