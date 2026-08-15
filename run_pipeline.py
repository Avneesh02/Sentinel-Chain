"""Main pipeline orchestrator for SentinelChain AI."""

import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.export_for_dashboard import export_for_dashboard
from src.config import DATA_PROCESSED, DATABASE_URL, METRICS_PATH, MODELS_DIR, SCHEMA_PATH
from src.decision_layer import generate_decisions, run_impact_analysis
from src.etl import run_etl
from src.findings import generate_findings
from src.forecasting import run_forecasting, save_forecast_metrics
from src.genai_report import generate_reports
from src.guardrails import run_guardrails
from src.monitoring import monitor_forecasts, monitor_risk_predictions
from src.network import run_network_analysis
from src.risk_classifier import explain_prediction, run_classification, save_classification_metrics
from src.risk_engine import run_risk_engine, save_risk_metrics, validate_risk_engine


def load_to_postgresql(df: pd.DataFrame, tables: dict) -> bool:
    """Load data to PostgreSQL if DATABASE_URL is configured."""
    if not DATABASE_URL:
        print("\nPostgreSQL: DATABASE_URL not set — skipping database load")
        print("  Set DATABASE_URL in .env to enable database loading")
        return False

    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(DATABASE_URL)

        # Execute schema
        with open(SCHEMA_PATH) as f:
            schema_sql = f.read()
        with engine.connect() as conn:
            for statement in schema_sql.split(";"):
                stmt = statement.strip()
                if stmt:
                    conn.execute(text(stmt))
            conn.commit()

        # Load fact orders (sample for performance)
        sample = df.head(5000).copy()
        sample.to_sql("fact_orders", engine, if_exists="append", index=False, method="multi", chunksize=500)

        for name, table_df in tables.items():
            if table_df is not None and len(table_df) > 0:
                table_df.to_sql(name, engine, if_exists="append", index=False, method="multi", chunksize=500)

        print(f"\nPostgreSQL: Loaded data to {len(tables) + 1} tables")
        return True

    except Exception as e:
        print(f"\nPostgreSQL: Connection failed — {e}")
        print("  Pipeline continues with file-based outputs")
        return False


def main():
    print("=" * 40)
    print("SentinelChain AI Pipeline")
    print("=" * 40)

    # 1-5. ETL
    etl_result = run_etl()
    df = etl_result["df"]
    categories = etl_result["categories"]
    regions = etl_result["regions"]

    # 7. Demand forecasting
    demand_result = run_forecasting(df, categories, regions, "demand")

    # 8. Revenue forecasting
    revenue_result = run_forecasting(df, categories, regions, "revenue")

    save_forecast_metrics({
        "demand": {
            "comparison": demand_result["comparison"],
            "selected_model": demand_result["selected_model"],
            "baseline_improvement_pct": demand_result["baseline_improvement_pct"],
        },
        "revenue": {
            "comparison": revenue_result["comparison"],
            "selected_model": revenue_result["selected_model"],
            "baseline_improvement_pct": revenue_result["baseline_improvement_pct"],
            "r2": revenue_result.get("r2"),
        },
    })

    # 9-10. Risk classification
    clf_result = run_classification(df)
    save_classification_metrics({
        "comparison": clf_result["comparison"],
        "selected_model": clf_result["selected_model"],
        "final_metrics": clf_result["final_metrics"],
    })

    # 11. SHAP explainability (sample order)
    sample_order_id = int(df["Order Id"].iloc[100])
    shap_result = explain_prediction(sample_order_id, df)
    shap_drivers = {sample_order_id: shap_result["top_drivers"][0]}

    # 12-13. Network analysis
    category_risk = (
        clf_result["predictions"]
        .groupby("category")["disruption_probability"]
        .mean()
        .to_dict()
    )
    network_result = run_network_analysis(df, categories, regions, category_risk)

    # 14. Risk engine
    risk_df = run_risk_engine(clf_result["predictions"], network_result["order_network"])
    validation = validate_risk_engine(risk_df, df)
    save_risk_metrics(validation)

    # 15. Impact analysis
    impact = run_impact_analysis(risk_df, df, network_result["impact"])

    # 16. Decision layer
    decisions = generate_decisions(risk_df, shap_drivers)

    # 17-18. Guardrails + GenAI
    reports_df = generate_reports(decisions, impact, max_reports=5)
    audit_records = []
    for _, report in reports_df.iterrows():
        decision_row = decisions[decisions["order_id"] == report["order_id"]].iloc[0]
        audit = run_guardrails(
            report["order_id"],
            decision_row,
            report["brief_text"],
            {"categories": categories, "regions": regions},
        )
        audit_records.append(audit)

    # 19. Monitoring
    forecast_monitor = monitor_forecasts(demand_result["forecasts"])
    risk_monitor = monitor_risk_predictions(risk_df, df)

    # 6. PostgreSQL loading
    db_tables = {
        "forecast_outputs": demand_result["forecasts"],
        "risk_scores": risk_df[[
            c for c in risk_df.columns
            if c in ("Order Id", "order_id", "disruption_probability", "network_score", "final_risk_score", "risk_level")
        ]],
        "decisions": decisions,
        "genai_reports": reports_df,
        "monitoring_results": forecast_monitor,
        "network_impact": network_result["impact"],
    }
    db_loaded = load_to_postgresql(df, db_tables)

    # 20. Dashboard data exports
    print("\n--- Dashboard Data Exports ---")
    risk_export = risk_df.copy()
    risk_export["order_id"] = risk_export.get("Order Id", risk_export.get("order_id"))
    fact_export = df[[
        "Order Id", "order_date", "category", "region", "shipping_mode",
        "order_quantity", "order_value", "late_delivery_risk", "delivery_status",
    ]].drop_duplicates(subset=["Order Id"]).copy()
    fact_export = fact_export.merge(
        risk_df[["Order Id", "final_risk_score", "risk_level"]].rename(columns={"Order Id": "Order Id"}),
        on="Order Id",
        how="left",
    )

    exports = export_for_dashboard(
        fact_orders=fact_export,
        risk_scores=risk_export,
        decisions=decisions,
        forecasts=pd.concat([demand_result["forecasts"], revenue_result["forecasts"]]),
        network_impact=network_result["impact"],
        genai_reports=reports_df,
    )

    # Save decisions and audit locally
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    decisions.to_parquet(DATA_PROCESSED / "decisions.parquet", index=False)
    risk_df.to_parquet(DATA_PROCESSED / "risk_scores.parquet", index=False)
    with open(DATA_PROCESSED / "audit_log.json", "w") as f:
        json.dump(audit_records, f, indent=2)

    # 21. Findings
    generate_findings(df, risk_df, validation)

    # Final summary
    high_risk_count = len(risk_df[risk_df["risk_level"].isin(["High", "Critical"])])
    critical_count = len(risk_df[risk_df["risk_level"] == "Critical"])

    print("\n" + "=" * 40)
    print("SentinelChain AI Pipeline Complete")
    print("=" * 40)
    print(f"\nRows processed: {len(df):,}")
    print(f"Selected categories: {', '.join(categories)}")
    print(f"Selected regions: {', '.join(regions)}")
    print(f"\nSelected forecasting model (demand): {demand_result['selected_model']}")
    print(f"Selected forecasting model (revenue): {revenue_result['selected_model']}")
    print(f"Selected risk model: {clf_result['selected_model']}")
    print(f"\nHigh-risk orders: {high_risk_count:,}")
    print(f"Critical-risk orders: {critical_count:,}")
    print(f"Revenue exposure: ${impact['revenue_exposure']:,.0f}")
    print(f"\nReports generated: {len(reports_df)}")
    print(f"Dashboard data exports: {len(exports)} files")
    print(f"\nFindings: findings.md")
    print(f"Metrics: models/metrics.json")
    print("=" * 40)


if __name__ == "__main__":
    main()
