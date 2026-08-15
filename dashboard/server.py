"""FastAPI host for the SentinelChain interactive Plotly Dash dashboard."""

from fastapi import FastAPI, Query
from fastapi.responses import RedirectResponse
from starlette.middleware.wsgi import WSGIMiddleware

from dashboard.app import DATA, app as dash_app


app = FastAPI(
    title="SentinelChain AI API",
    description="API and interactive dashboard for supply-chain risk intelligence.",
    version="1.0.0",
)


# @app.get("/", include_in_schema=False)
# def home() -> RedirectResponse:
#     """Send visitors directly to the interactive dashboard."""
#     return RedirectResponse(url="/dashboard/")


@app.get("/api/health")
def health() -> dict:
    """Simple readiness endpoint for local or cloud deployment checks."""
    return {"status": "ok", "service": "SentinelChain AI"}


@app.get("/api/summary")
def summary() -> dict:
    """Return headline risk measures for integrations or status cards."""
    orders = DATA["orders"]
    high = orders[orders["final_risk_score"] >= 0.70]
    return {
        "total_orders": int(orders["order_id"].nunique()),
        "total_revenue": round(float(orders["total_order_value"].sum()), 2),
        "average_risk_score": round(float(orders["final_risk_score"].mean()), 4),
        "late_delivery_rate": round(float(orders["late_delivery_risk"].mean()), 4),
        "high_risk_orders": int(high["order_id"].nunique()),
        "revenue_exposure": round(float(high["total_order_value"].sum()), 2),
    }


@app.get("/api/orders")
def orders(
    category: str | None = None,
    region: str | None = None,
    risk_level: str | None = Query(default=None, pattern="^(Low|Medium|High|Critical)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict]:
    """Return a bounded, filterable order-risk list for external consumers."""
    result = DATA["orders"].copy()
    if category:
        result = result[result["category"] == category]
    if region:
        result = result[result["region"] == region]
    if risk_level:
        result = result[result["risk_level"] == risk_level]
    fields = ["order_id", "order_date", "category", "region", "shipping_mode", "total_order_value", "final_risk_score", "risk_level"]
    return result.sort_values("final_risk_score", ascending=False).head(limit)[fields].assign(order_date=lambda df: df["order_date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")


# Dash remains responsible for the interactive UI; FastAPI provides the ASGI host
# and versioned endpoints while Starlette bridges Dash's WSGI server.
app.mount("/", WSGIMiddleware(dash_app.server))