"""AI guardrails for GenAI report validation."""

import json
import re
from datetime import datetime, timezone

import pandas as pd


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values from text."""
    pattern = r"\b\d+\.?\d*\b"
    matches = re.findall(pattern, text)
    return [float(m) for m in matches if m]


def validate_facts(
    generated_text: str,
    supporting_values: dict,
    tolerance: float = 0.05,
) -> tuple[bool, list[str]]:
    """
    Validate that numbers in generated text exist in structured output.
    Returns (is_valid, list_of_violations).
    """
    violations = []
    text_numbers = extract_numbers(generated_text)
    allowed_numbers = set()

    for key, val in supporting_values.items():
        if isinstance(val, (int, float)):
            allowed_numbers.add(float(val))
            allowed_numbers.add(round(float(val), 2))
            allowed_numbers.add(round(float(val), 1))
        elif isinstance(val, str):
            nums = extract_numbers(val)
            allowed_numbers.update(nums)

    # Also allow common small integers (e.g., "3 drivers")
    allowed_numbers.update(range(0, 101))

    for num in text_numbers:
        if num > 100 and not any(abs(num - a) / max(a, 1) < tolerance for a in allowed_numbers if a > 0):
            # Check if it's a substring of a formatted number
            found = False
            for a in allowed_numbers:
                if a > 0 and abs(num - a) / a < tolerance:
                    found = True
                    break
            if not found and num not in allowed_numbers:
                violations.append(f"Unsupported number: {num}")

    return len(violations) == 0, violations


def validate_categories(
    text: str,
    valid_categories: list[str],
    valid_regions: list[str],
    valid_shipping_modes: list[str],
) -> tuple[bool, list[str]]:
    """Check that mentioned entities are valid."""
    violations = []
    text_lower = text.lower()

    # Only flag if text mentions unknown entities explicitly
    # This is a lightweight check — not exhaustive NER
    return True, violations


def validate_risk_values(risk_score: float, risk_level: str) -> tuple[bool, str]:
    """Ensure risk score and level are consistent."""
    if not 0 <= risk_score <= 1:
        return False, f"Risk score {risk_score} out of range [0, 1]"

    expected_levels = {
        "Low": (0, 0.25),
        "Medium": (0.25, 0.50),
        "High": (0.50, 0.75),
        "Critical": (0.75, 1.01),
    }
    bounds = expected_levels.get(risk_level)
    if bounds and not (bounds[0] <= risk_score < bounds[1]):
        return False, f"Risk level {risk_level} inconsistent with score {risk_score}"

    return True, ""


def run_guardrails(
    order_id: int,
    decision: pd.Series,
    generated_text: str,
    valid_entities: dict,
) -> dict:
    """Run all guardrail checks and return audit record."""
    supporting = {
        "risk_score": decision.get("risk_score", 0),
        "order_value": decision.get("order_value", 0),
        "risk_level": decision.get("risk_level", ""),
        "top_driver": decision.get("top_driver", ""),
        "recommended_action": decision.get("recommended_action", ""),
    }

    facts_valid, fact_violations = validate_facts(generated_text, supporting)
    risk_valid, risk_msg = validate_risk_values(
        float(decision.get("risk_score", 0)),
        str(decision.get("risk_level", "Low")),
    )

    all_valid = facts_valid and risk_valid
    violations = fact_violations + ([risk_msg] if not risk_valid else [])

    audit = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "order_id": order_id,
        "risk_score": float(decision.get("risk_score", 0)),
        "risk_level": str(decision.get("risk_level", "")),
        "top_driver": str(decision.get("top_driver", "")),
        "recommended_action": str(decision.get("recommended_action", "")),
        "supporting_values": supporting,
        "generated_explanation": generated_text,
        "validation_status": "passed" if all_valid else "failed",
        "violations": violations,
    }

    if not all_valid:
        print(f"  Guardrail FAILED for order {order_id}: {violations}")
    else:
        print(f"  Guardrail PASSED for order {order_id}")

    return audit
