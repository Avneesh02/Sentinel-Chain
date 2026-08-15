"""Basic prediction vs actual monitoring with drift detection."""

import pandas as pd

from src.config import DRIFT_THRESHOLD, ROLLING_WINDOW


def monitor_forecasts(forecasts_df: pd.DataFrame) -> pd.DataFrame:
    """Track forecast error and flag drift."""
    if forecasts_df.empty:
        return pd.DataFrame()

    df = forecasts_df.copy()
    df["error"] = df["actual_value"] - df["forecast_value"]
    df["abs_error"] = df["error"].abs()
    df["pct_error"] = df["abs_error"] / df["actual_value"].replace(0, 1) * 100
    df["rolling_error"] = df["abs_error"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    df["drift_flag"] = df["rolling_error"] > df["rolling_error"].mean() * (1 + DRIFT_THRESHOLD)

    drift_count = df["drift_flag"].sum()
    print(f"\nMonitoring: {len(df)} forecast points, {drift_count} drift flags")

    return df


def monitor_risk_predictions(
    risk_df: pd.DataFrame,
    actual_df: pd.DataFrame,
) -> pd.DataFrame:
    """Monitor risk prediction vs actual late delivery."""
    id_col = "Order Id" if "Order Id" in risk_df.columns else "order_id"
    actual_id = "Order Id" if "Order Id" in actual_df.columns else "order_id"

    merged = risk_df.merge(
        actual_df[[actual_id, "late_delivery_risk"]],
        left_on=id_col,
        right_on=actual_id,
        how="inner",
    )

    merged["prediction"] = merged["final_risk_score"]
    merged["actual"] = merged["late_delivery_risk"]
    merged["error"] = merged["actual"] - merged["prediction"]
    merged["abs_error"] = merged["error"].abs()
    merged["rolling_error"] = merged["abs_error"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    merged["drift_flag"] = merged["rolling_error"] > DRIFT_THRESHOLD

    drift_count = merged["drift_flag"].sum()
    avg_error = merged["abs_error"].mean()
    print(f"Risk monitoring: avg error={avg_error:.4f}, drift flags={drift_count}")

    return merged[["prediction", "actual", "error", "abs_error", "rolling_error", "drift_flag"]]
