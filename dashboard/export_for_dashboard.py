"""Export clean datasets consumed by the interactive dashboard."""

from pathlib import Path

import pandas as pd

from src.config import DASHBOARD_DATA_DIR


def _clean_export(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize names and date types for CSV dashboard data."""
    out = df.copy()
    out.columns = [
        c.lower().replace(" ", "_").replace("(", "").replace(")", "")
        for c in out.columns
    ]
    # Drop duplicate columns created by joins before writing a CSV.
    out = out.loc[:, ~out.columns.duplicated()].copy()
    for col in out.select_dtypes(include="datetime64").columns:
        out[col] = pd.to_datetime(out[col]).dt.date
    return out.reset_index(drop=True)


def export_for_dashboard(
    fact_orders: pd.DataFrame,
    risk_scores: pd.DataFrame,
    decisions: pd.DataFrame,
    forecasts: pd.DataFrame,
    network_impact: pd.DataFrame,
    genai_reports: pd.DataFrame,
) -> dict[str, Path]:
    """Export datasets used by the Plotly Dash application."""
    DASHBOARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
    exports = {}
    datasets = {
        "fact_orders": fact_orders,
        "risk_scores": risk_scores,
        "decisions": decisions,
        "forecast_outputs": forecasts,
        "network_impact": network_impact,
        "genai_reports": genai_reports,
    }

    for name, df in datasets.items():
        if df is not None and len(df) > 0:
            path = DASHBOARD_DATA_DIR / f"{name}.csv"
            clean = _clean_export(df)
            clean.to_csv(path, index=False)
            exports[name] = path
            print(f"  Exported {name}: {len(clean):,} rows -> {path}")

    return exports
