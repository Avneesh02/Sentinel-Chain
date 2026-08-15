"""Rule-based decision layer for risk mitigation recommendations."""

import pandas as pd

from src.config import RISK_THRESHOLD


def _recommend_action(row: pd.Series) -> str:
    """Generate rule-based recommendation from risk drivers."""
    risk = row.get("final_risk_score", 0)
    level = row.get("risk_level", "Low")
    top_driver = str(row.get("top_driver", ""))

    if level == "Critical":
        if "route" in top_driver.lower() or "delay" in top_driver.lower():
            return "Escalate: Review alternate route and expedite shipping"
        if "network" in top_driver.lower() or "dependency" in top_driver.lower():
            return "Escalate: Activate alternate sourcing plan"
        return "Escalate: Immediate review required"

    if level == "High":
        if "route" in top_driver.lower() or "historical_route" in top_driver.lower():
            return "Review alternate route"
        if "shipping" in top_driver.lower():
            return "Review shipping mode and carrier options"
        if "demand" in top_driver.lower() or "rolling" in top_driver.lower():
            return "Consider inventory/capacity planning"
        if "network" in top_driver.lower() or "dependency" in top_driver.lower():
            return "Review alternate sourcing"
        return "Monitor closely and prepare contingency"

    if level == "Medium":
        if risk >= 0.5:
            return "Monitor order and verify shipping schedule"
        return "Standard processing — no action required"

    return "Standard processing — no action required"


def _summarize_impact(row: pd.Series) -> str:
    """Summarize potential business impact."""
    parts = []
    if row.get("category"):
        parts.append(f"Category: {row['category']}")
    if row.get("region"):
        parts.append(f"Region: {row['region']}")
    if row.get("order_value"):
        parts.append(f"Order value: ${row['order_value']:,.2f}")
    if row.get("network_score", 0) > 0.5:
        parts.append("Network dependency risk elevated")
    return "; ".join(parts) if parts else "Limited impact expected"


def generate_decisions(
    risk_df: pd.DataFrame,
    shap_drivers: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Generate structured decisions for each order."""
    id_col = "Order Id" if "Order Id" in risk_df.columns else "order_id"

    decisions = risk_df.copy()
    if shap_drivers:
        decisions["top_driver"] = decisions[id_col].map(shap_drivers).fillna("disruption_probability")
    else:
        decisions["top_driver"] = "disruption_probability"

    decisions["impact"] = decisions.apply(_summarize_impact, axis=1)
    decisions["recommended_action"] = decisions.apply(_recommend_action, axis=1)

    output = decisions[[
        id_col, "final_risk_score", "risk_level", "top_driver", "impact", "recommended_action",
        "category", "region", "order_value",
    ]].copy()
    output.columns = [
        "order_id", "risk_score", "risk_level", "top_driver",
        "impact", "recommended_action", "category", "region", "order_value",
    ]

    high_count = len(output[output["risk_level"].isin(["High", "Critical"])])
    print(f"\nDecisions generated: {len(output)} ({high_count} high/critical)")

    return output


def run_impact_analysis(
    risk_df: pd.DataFrame,
    df: pd.DataFrame,
    network_impact: pd.DataFrame,
) -> dict:
    """Calculate affected entities and revenue exposure."""
    high_risk = risk_df[risk_df["final_risk_score"] >= RISK_THRESHOLD]

    id_col = "Order Id" if "Order Id" in df.columns else "order_id"
    risk_id = "Order Id" if "Order Id" in high_risk.columns else "order_id"

    affected_orders = df[df[id_col].isin(high_risk[risk_id])]

    impact = {
        "affected_products": affected_orders["category"].nunique() if "category" in affected_orders else 0,
        "affected_orders": len(affected_orders),
        "affected_regions": affected_orders["region"].nunique() if "region" in affected_orders else 0,
        "affected_routes": affected_orders["route_key"].nunique() if "route_key" in affected_orders else 0,
        "revenue_exposure": round(affected_orders["order_value"].sum(), 2),
        "network_suppliers_at_risk": len(network_impact[network_impact["propagated_risk"] > 0.5]) if len(network_impact) else 0,
    }

    print("\n--- Impact Analysis ---")
    for k, v in impact.items():
        print(f"  {k}: {v}")

    return impact
