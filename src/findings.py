"""Generate findings.md from actual dataset computations."""

from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT


def generate_findings(df: pd.DataFrame, risk_df: pd.DataFrame, validation: dict) -> Path:
    """Compute and write real findings from the dataset."""
    findings = []

    # 1. Late delivery concentration
    late_rate = df["late_delivery_risk"].mean()
    by_mode = df.groupby("shipping_mode")["late_delivery_risk"].mean().sort_values(ascending=False)
    worst_mode = by_mode.index[0]
    worst_mode_rate = by_mode.iloc[0]
    findings.append(
        f"**Late Delivery Concentration**: Overall late delivery rate is {late_rate:.1%}. "
        f"'{worst_mode}' shipping mode has the highest late rate at {worst_mode_rate:.1%}."
    )

    # 2. Category demand concentration
    cat_share = df.groupby("category").size() / len(df)
    top_cat = cat_share.idxmax()
    top_cat_pct = cat_share.max()
    findings.append(
        f"**Category Demand Concentration**: '{top_cat}' accounts for {top_cat_pct:.1%} "
        f"of all orders in the scoped dataset."
    )

    # 3. Regional risk
    reg_late = df.groupby("region")["late_delivery_risk"].mean().sort_values(ascending=False)
    worst_reg = reg_late.index[0]
    worst_reg_rate = reg_late.iloc[0]
    findings.append(
        f"**Regional Risk**: '{worst_reg}' has the highest late delivery rate at {worst_reg_rate:.1%}."
    )

    # 4. Revenue exposure
    high_risk = risk_df[risk_df["final_risk_score"] >= 0.70]
    rev_exposure = high_risk["order_value"].sum()
    total_rev = df["order_value"].sum()
    findings.append(
        f"**Revenue Exposure**: High-risk orders (score >= 0.70) represent "
        f"${rev_exposure:,.0f} ({rev_exposure/total_rev:.1%} of total revenue)."
    )

    # 5. Route/shipping risk from validation
    if validation.get("high_risk_capture_rate"):
        findings.append(
            f"**Risk Engine Validation**: The risk engine captures "
            f"{validation['high_risk_capture_rate']:.1%} of actual late deliveries "
            f"with a false alert rate of {validation['false_alert_rate']:.1%}."
        )

    path = PROJECT_ROOT / "findings.md"
    with open(path, "w") as f:
        f.write("# SentinelChain AI — Key Findings\n\n")
        f.write("All findings computed from the DataCo dataset.\n\n")
        for i, finding in enumerate(findings, 1):
            f.write(f"{i}. {finding}\n\n")

    print(f"\nFindings written to {path}")
    return path
