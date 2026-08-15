"""GenAI risk report generation using Anthropic API."""

import os
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def _build_prompt(decision: dict, impact: dict) -> str:
    """Build grounded prompt from structured data only."""
    return f"""You are a supply chain risk analyst. Write a 3-4 sentence executive risk brief.

STRICT RULES:
- Only use the facts provided below
- Never invent numbers
- Never modify model predictions
- Never create unsupported claims
- If information is unavailable, say so

FACTS:
- Order ID: {decision.get('order_id')}
- Risk Score: {decision.get('risk_score', 0):.2f}
- Risk Level: {decision.get('risk_level')}
- Top Risk Driver: {decision.get('top_driver')}
- Category: {decision.get('category')}
- Region: {decision.get('region')}
- Order Value: ${decision.get('order_value', 0):,.2f}
- Recommended Action: {decision.get('recommended_action')}
- Impact: {decision.get('impact')}
- Revenue Exposure (high-risk segment): ${impact.get('revenue_exposure', 0):,.2f}
- Affected Orders: {impact.get('affected_orders', 'N/A')}
- Affected Regions: {impact.get('affected_regions', 'N/A')}

Write the brief now:"""


def generate_live_report(decision: dict, impact: dict) -> str:
    """Generate a grounded brief with Anthropic; never substitute a template."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=300,
        messages=[{"role": "user", "content": _build_prompt(decision, impact)}],
    )
    return message.content[0].text.strip()


def generate_report(decision: dict, impact: dict) -> str:
    """Generate a report during the pipeline, falling back only on API failure."""
    try:
        return generate_live_report(decision, impact)

    except Exception as e:
        print(f"  GenAI API error: {e}. Using fallback template.")
        return _fallback_report(decision, impact)


def _fallback_report(decision: dict, impact: dict) -> str:
    """Template-based report when API is unavailable."""
    return (
        f"Order {decision.get('order_id')} has a {decision.get('risk_level')} risk level "
        f"with a score of {decision.get('risk_score', 0):.2f}. "
        f"The primary driver is {decision.get('top_driver')}, affecting the "
        f"{decision.get('category')} category in {decision.get('region')}. "
        f"Recommended action: {decision.get('recommended_action')}. "
        f"Order value exposure is ${decision.get('order_value', 0):,.2f}."
    )


def generate_reports(
    decisions_df: pd.DataFrame,
    impact: dict,
    max_reports: int = 10,
) -> pd.DataFrame:
    """Generate GenAI reports for high/critical risk orders."""
    high_risk = decisions_df[
        decisions_df["risk_level"].isin(["High", "Critical"])
    ].drop_duplicates(subset=["order_id"]).head(max_reports)

    reports = []
    for _, row in high_risk.iterrows():
        decision_dict = row.to_dict()
        brief = generate_report(decision_dict, impact)
        reports.append({
            "order_id": row["order_id"],
            "brief_text": brief,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })
        print(f"  Report generated for order {row['order_id']}")

    api_status = "active" if os.getenv("ANTHROPIC_API_KEY") else "fallback (no API key)"
    print(f"\nGenAI reports: {len(reports)} generated ({api_status})")

    return pd.DataFrame(reports)
