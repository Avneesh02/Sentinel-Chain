"""Risk engine: combine disruption probability and network risk."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DISRUPTION_WEIGHT,
    METRICS_PATH,
    MODELS_DIR,
    NETWORK_WEIGHT,
    RISK_LEVEL_HIGH,
    RISK_LEVEL_LOW,
    RISK_LEVEL_MEDIUM,
    RISK_THRESHOLD,
)


def assign_risk_level(score: float) -> str:
    """Map risk score to level."""
    if score < RISK_LEVEL_LOW:
        return "Low"
    if score < RISK_LEVEL_MEDIUM:
        return "Medium"
    if score < RISK_LEVEL_HIGH:
        return "High"
    return "Critical"


def compute_final_risk(
    disruption_prob: pd.Series,
    network_score: pd.Series,
) -> pd.Series:
    """Combine disruption and network risk with configurable weights."""
    final = (
        DISRUPTION_WEIGHT * disruption_prob
        + NETWORK_WEIGHT * network_score
    )
    return final.clip(0, 1)


def run_risk_engine(
    predictions_df: pd.DataFrame,
    order_network_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge predictions and compute final risk scores."""
    merged = predictions_df.merge(
        order_network_df[["order_id", "network_score"]],
        left_on="Order Id" if "Order Id" in predictions_df.columns else "order_id",
        right_on="order_id",
        how="left",
        suffixes=("", "_net"),
    )
    id_col = "Order Id" if "Order Id" in merged.columns else "order_id"

    merged["network_score"] = merged["network_score"].fillna(0.3)
    merged["final_risk_score"] = compute_final_risk(
        merged["disruption_probability"],
        merged["network_score"],
    )
    merged["risk_level"] = merged["final_risk_score"].apply(assign_risk_level)

    # One row per order
    id_col = "Order Id" if "Order Id" in merged.columns else "order_id"
    merged = merged.drop_duplicates(subset=[id_col])

    print(f"\nRisk engine weights: disruption={DISRUPTION_WEIGHT}, network={NETWORK_WEIGHT}")
    print(f"Risk score range: {merged['final_risk_score'].min():.3f} - {merged['final_risk_score'].max():.3f}")

    level_counts = merged["risk_level"].value_counts()
    print(f"Risk level distribution:\n{level_counts.to_string()}")

    return merged


def validate_risk_engine(
    risk_df: pd.DataFrame,
    actual_df: pd.DataFrame,
) -> dict:
    """
    Business validation: do higher risk scores correlate with late delivery?
    """
    id_col = "Order Id" if "Order Id" in risk_df.columns else "order_id"
    actual_id = "Order Id" if "Order Id" in actual_df.columns else "order_id"

    value_col = "order_value"
    merge_cols = [actual_id, "late_delivery_risk"]
    if value_col in actual_df.columns:
        merge_cols.append(value_col)
    elif "Sales" in actual_df.columns:
        merge_cols.append("Sales")
        value_col = "Sales"

    merged = risk_df.merge(
        actual_df[merge_cols],
        left_on=id_col,
        right_on=actual_id,
        how="inner",
        suffixes=("", "_actual"),
    ).drop_duplicates(subset=[id_col])

    # Resolve order_value column after potential suffix
    if "order_value" not in merged.columns:
        if "order_value_actual" in merged.columns:
            merged["order_value"] = merged["order_value_actual"]
        elif "Sales" in merged.columns:
            merged["order_value"] = merged["Sales"]

    bucket_stats = []
    for level in ["Low", "Medium", "High", "Critical"]:
        subset = merged[merged["risk_level"] == level]
        if len(subset) == 0:
            continue
        bucket_stats.append({
            "risk_level": level,
            "order_count": len(subset),
            "avg_predicted_risk": round(subset["final_risk_score"].mean(), 4),
            "actual_late_delivery_rate": round(subset["late_delivery_risk"].mean(), 4),
            "avg_order_value": round(subset["order_value"].mean(), 2),
            "revenue_exposure": round(subset["order_value"].sum(), 2),
        })

    high_risk = merged[merged["final_risk_score"] >= RISK_THRESHOLD]
    actual_late = merged[merged["late_delivery_risk"] == 1]

    capture_rate = (
        len(high_risk[high_risk["late_delivery_risk"] == 1]) / len(actual_late)
        if len(actual_late) > 0 else 0
    )
    false_alert_rate = (
        len(high_risk[high_risk["late_delivery_risk"] == 0]) / len(high_risk)
        if len(high_risk) > 0 else 0
    )
    revenue_captured = high_risk["order_value"].sum()

    validation = {
        "bucket_statistics": bucket_stats,
        "high_risk_capture_rate": round(capture_rate, 4),
        "false_alert_rate": round(false_alert_rate, 4),
        "revenue_exposure_captured": round(revenue_captured, 2),
        "high_risk_orders": len(high_risk),
        "critical_orders": len(merged[merged["risk_level"] == "Critical"]),
    }

    print("\n--- Risk Engine Business Validation ---")
    for b in bucket_stats:
        print(
            f"  {b['risk_level']}: {b['order_count']} orders, "
            f"late rate={b['actual_late_delivery_rate']:.2%}, "
            f"revenue=${b['revenue_exposure']:,.0f}"
        )
    print(f"  High-risk capture rate: {capture_rate:.2%}")
    print(f"  False alert rate: {false_alert_rate:.2%}")

    return validation


def save_risk_metrics(validation: dict) -> None:
    """Save risk engine metrics."""
    existing = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            existing = json.load(f)
    existing["risk_engine"] = validation
    with open(METRICS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
