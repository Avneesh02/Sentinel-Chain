"""Interactive Plotly Dash dashboard for SentinelChain AI."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, callback, dash_table, dcc, html, no_update

from src.genai_report import generate_live_report


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dashboard"
RISK_COLORS = {
    "Low": "#43A047",
    "Medium": "#F4B740",
    "High": "#F28E2B",
    "Critical": "#E15759",
}
PLOTLY_TEMPLATE = "plotly_white"


def _read_csv(name: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Run 'python run_pipeline.py' before starting the dashboard."
        )
    return pd.read_csv(path, parse_dates=parse_dates)


def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load and combine exported pipeline data for dashboard use."""
    orders = _read_csv("fact_orders.csv", ["order_date"])
    risk = _read_csv("risk_scores.csv")
    decisions = _read_csv("decisions.csv")
    forecasts = _read_csv("forecast_outputs.csv")
    network = _read_csv("network_impact.csv")
    briefs = _read_csv("genai_reports.csv", ["generated_at"])

    # Older exports can contain an automatically renamed duplicate order ID.
    risk = risk.drop(columns=[c for c in risk.columns if c.startswith("order_id.")], errors="ignore")
    risk = risk.drop_duplicates(subset=["order_id"])
    enrich_cols = [c for c in ["order_id", "disruption_probability", "network_score", "order_value"] if c in risk]
    risk_enrichment = risk[enrich_cols].rename(columns={"order_value": "total_order_value"})
    orders = orders.merge(risk_enrichment, on="order_id", how="left", suffixes=("", "_risk"))
    orders["total_order_value"] = orders["total_order_value"].fillna(orders["order_value"])
    return {
        "orders": orders,
        "decisions": decisions,
        "forecasts": forecasts,
        "network": network,
        "briefs": briefs,
    }


DATA = load_dashboard_data()


def _card(label: str, value: str, tone: str = "") -> html.Div:
    return html.Div([html.Div(label, className="metric-label"), html.Div(value, className=f"metric-value {tone}")], className="metric-card")


def _empty_figure(message: str):
    fig = px.scatter(template=PLOTLY_TEMPLATE)
    fig.add_annotation(text=message, showarrow=False, font={"size": 16, "color": "#607080"})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _filtered_orders(start_date, end_date, categories, regions, modes, levels) -> pd.DataFrame:
    df = DATA["orders"].copy()
    if start_date:
        df = df[df["order_date"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["order_date"] <= pd.Timestamp(end_date)]
    for column, values in [("category", categories), ("region", regions), ("shipping_mode", modes), ("risk_level", levels)]:
        if values:
            df = df[df[column].isin(values)]
    return df


app = Dash(
    __name__,
    title="SentinelChain AI",
    # FastAPI mounts the Dash WSGI app at /dashboard. Browser requests use this
    # prefix while the internal Flask routes remain relative to the mount point.
    requests_pathname_prefix="/",
    routes_pathname_prefix="/",
)
server = app.server
orders = DATA["orders"]

app.layout = html.Div([
    html.Header([
        html.Div([html.H1("SentinelChain AI"), html.P("Supply Chain Risk Command Center")]),
        html.Div("Historical snapshot • Supplier network is synthetic", className="header-note"),
    ], className="header"),
    html.Div([
        dcc.DatePickerRange(id="date-filter", min_date_allowed=orders["order_date"].min(), max_date_allowed=orders["order_date"].max(), start_date=orders["order_date"].min(), end_date=orders["order_date"].max()),
        dcc.Dropdown(sorted(orders["category"].dropna().unique()), multi=True, placeholder="All categories", id="category-filter"),
        dcc.Dropdown(sorted(orders["region"].dropna().unique()), multi=True, placeholder="All regions", id="region-filter"),
        dcc.Dropdown(sorted(orders["shipping_mode"].dropna().unique()), multi=True, placeholder="All shipping modes", id="mode-filter"),
        dcc.Dropdown([{"label": level, "value": level} for level in RISK_COLORS], multi=True, placeholder="All risk levels", id="risk-filter"),
        html.Div([html.Label("High-risk threshold"), dcc.Slider(0.50, 0.90, 0.05, value=0.70, marks={0.5: "0.50", 0.7: "0.70", 0.9: "0.90"}, id="risk-threshold")], className="threshold-control"),
    ], className="filters"),
    dcc.Tabs([
        dcc.Tab(label="Risk overview", children=[html.Div(id="kpis", className="kpi-grid"), html.Div(id="insight-notes", className="insight-notes"), dcc.Loading(html.Div([dcc.Graph(id="risk-trend"), dcc.Graph(id="risk-distribution"), dcc.Graph(id="regional-exposure"), dcc.Graph(id="delivery-rate"), dcc.Graph(id="risk-value-scatter"), dcc.Graph(id="late-delivery-heatmap")], className="chart-grid"))]),
        dcc.Tab(label="Forecast performance", children=[html.Div([dcc.Dropdown(["demand", "revenue"], "revenue", clearable=False, id="forecast-type", className="forecast-filter"), dcc.Graph(id="forecast-line"), dcc.Graph(id="forecast-error")], className="chart-grid")]),
        dcc.Tab(label="Supplier network", children=[html.Div([dcc.Graph(id="supplier-risk"), dcc.Graph(id="supplier-exposure")], className="chart-grid")]),
        dcc.Tab(label="Action center", children=[html.Div([dcc.Graph(id="actions"), dcc.Graph(id="drivers")], className="chart-grid"), html.Div([html.Button("Download filtered orders", id="download-button", className="download-button"), dcc.Download(id="download-orders")]), html.H3("Priority orders"), dash_table.DataTable(id="priority-table", data=[], columns=[], page_size=10, row_selectable="single", style_table={"overflowX": "auto"}, style_cell={"padding": "10px", "textAlign": "left"}), html.Div([html.Button("Generate Anthropic brief for selected order", id="generate-brief-button", className="generate-brief-button"), html.Div(id="live-brief-status", className="live-brief-status")]), html.H3("Executive AI briefs"), html.Div(id="brief-panel", className="brief-panel")]),
    ], className="tabs"),
], className="app-shell")


@callback(
    Output("kpis", "children"), Output("risk-trend", "figure"), Output("risk-distribution", "figure"),
    Output("regional-exposure", "figure"), Output("delivery-rate", "figure"), Output("risk-value-scatter", "figure"), Output("late-delivery-heatmap", "figure"), Output("insight-notes", "children"),
    Output("forecast-line", "figure"), Output("forecast-error", "figure"), Output("supplier-risk", "figure"),
    Output("supplier-exposure", "figure"), Output("actions", "figure"), Output("drivers", "figure"),
    Output("priority-table", "data"), Output("priority-table", "columns"), Output("brief-panel", "children"),
    Input("date-filter", "start_date"), Input("date-filter", "end_date"), Input("category-filter", "value"),
    Input("region-filter", "value"), Input("mode-filter", "value"), Input("risk-filter", "value"), Input("forecast-type", "value"), Input("risk-threshold", "value"),
)
def update_dashboard(start_date, end_date, categories, regions, modes, levels, forecast_type, risk_threshold):
    df = _filtered_orders(start_date, end_date, categories, regions, modes, levels)
    revenue = df["total_order_value"].sum()
    high = df[df["final_risk_score"] >= risk_threshold]
    late_rate = df["late_delivery_risk"].mean() if len(df) else 0
    kpis = [
        _card("Total revenue", f"${revenue:,.0f}"), _card("Total orders", f"{df['order_id'].nunique():,}"),
        _card("Average risk", f"{df['final_risk_score'].mean():.2f}" if len(df) else "—"),
        _card(f"High-risk orders (≥ {risk_threshold:.2f})", f"{high['order_id'].nunique():,}", "warning"),
        _card("Critical orders", f"{(df['risk_level'] == 'Critical').sum():,}", "critical"),
        _card("Late delivery rate", f"{late_rate:.1%}", "warning"),
    ]
    if df.empty:
        empty = _empty_figure("No orders match the selected filters")
        return (
            kpis, empty, empty, empty, empty, empty, empty,
            html.P("Adjust the dashboard filters to view insights."),
            empty, empty, empty, empty, empty, empty,
            [], [], html.P("No matching briefs."),
        )

    monthly = df.assign(month=df["order_date"].dt.to_period("M").astype(str)).groupby("month", as_index=False)["final_risk_score"].mean()
    risk_trend = px.line(monthly, x="month", y="final_risk_score", markers=True, title="Average risk score over time", template=PLOTLY_TEMPLATE)
    distribution = px.pie(df, names="risk_level", color="risk_level", color_discrete_map=RISK_COLORS, title="Order distribution by risk level", template=PLOTLY_TEMPLATE)
    region_exp = df[df["final_risk_score"] >= risk_threshold].groupby("region", as_index=False)["total_order_value"].sum().sort_values("total_order_value")
    regional = px.bar(region_exp, x="total_order_value", y="region", orientation="h", title="High-risk revenue exposure by region", template=PLOTLY_TEMPLATE)
    delivery = df.groupby("shipping_mode", as_index=False)["late_delivery_risk"].mean().sort_values("late_delivery_risk", ascending=False)
    delivery_fig = px.bar(delivery, x="shipping_mode", y="late_delivery_risk", title="Late-delivery rate by shipping mode", template=PLOTLY_TEMPLATE)
    delivery_fig.update_yaxes(tickformat=".0%")
    scatter = px.scatter(df, x="final_risk_score", y="total_order_value", color="risk_level", color_discrete_map=RISK_COLORS, hover_data=["order_id", "category", "region"], title="Order value versus risk", template=PLOTLY_TEMPLATE)
    heatmap_data = df.pivot_table(index="category", columns="region", values="late_delivery_risk", aggfunc="mean").fillna(0)
    heatmap = px.imshow(heatmap_data, text_auto=".1%", color_continuous_scale="YlOrRd", aspect="auto", title="Late-delivery rate by category and region", template=PLOTLY_TEMPLATE)
    highest_region = region_exp.iloc[-1] if len(region_exp) else None
    high_risk_note = f"{high['order_id'].nunique():,} orders exceed the selected risk threshold, exposing ${high['total_order_value'].sum():,.0f}."
    region_note = f"Highest current high-risk exposure: {highest_region['region']} (${highest_region['total_order_value']:,.0f})." if highest_region is not None else "No regional exposure exceeds the selected threshold."
    delivery_note = f"{delivery.iloc[0]['shipping_mode']} has the highest late-delivery rate ({delivery.iloc[0]['late_delivery_risk']:.1%})."
    notes = [html.Div([html.Strong("Decision signal: "), high_risk_note], className="insight"), html.Div([html.Strong("Regional focus: "), region_note], className="insight"), html.Div([html.Strong("Delivery watch: "), delivery_note], className="insight")]

    forecasts = DATA["forecasts"].copy()
    if categories:
        forecasts = forecasts[forecasts["category"].isin(categories)]
    if regions:
        forecasts = forecasts[forecasts["region"].isin(regions)]
    forecasts = forecasts[forecasts["forecast_type"] == forecast_type]
    if forecasts.empty:
        forecast_line = forecast_error = _empty_figure("No forecast data matches the selected filters")
    else:
        weekly = forecasts.groupby("year_week", as_index=False)[["actual_value", "forecast_value"]].sum()
        forecast_line = px.line(weekly, x="year_week", y=["actual_value", "forecast_value"], markers=True, title=f"{forecast_type.title()}: actual versus forecast", template=PLOTLY_TEMPLATE)
        forecasts["absolute_error"] = (forecasts["actual_value"] - forecasts["forecast_value"]).abs()
        by_category = forecasts.groupby("category", as_index=False)["absolute_error"].mean().sort_values("absolute_error")
        forecast_error = px.bar(by_category, x="absolute_error", y="category", orientation="h", title="Average forecast error by category", template=PLOTLY_TEMPLATE)

    network = DATA["network"].copy()
    if categories:
        network = network[network["category"].isin(categories)]
    supplier_risk = px.bar(network.nlargest(12, "propagated_risk").sort_values("propagated_risk"), x="propagated_risk", y="supplier_id", color="category", orientation="h", title="Top suppliers by propagated risk", template=PLOTLY_TEMPLATE)
    supplier_exposure = px.scatter(network, x="centrality_score", y="propagated_risk", size="revenue_exposure", color="category", hover_name="supplier_id", title="Supplier dependency and revenue exposure", template=PLOTLY_TEMPLATE)

    decisions = DATA["decisions"].copy()
    for column, values in [("category", categories), ("region", regions), ("risk_level", levels)]:
        if values:
            decisions = decisions[decisions[column].isin(values)]
    actions = px.bar(decisions["recommended_action"].value_counts().reset_index(name="orders"), x="orders", y="recommended_action", orientation="h", title="Recommended actions", template=PLOTLY_TEMPLATE)
    drivers = px.bar(decisions["top_driver"].value_counts().reset_index(name="orders"), x="orders", y="top_driver", title="Top risk drivers", template=PLOTLY_TEMPLATE)
    priority = decisions[decisions["risk_level"].isin(["High", "Critical"])].sort_values("risk_score", ascending=False).head(20)
    priority_fields = ["order_id", "category", "region", "order_value", "risk_score", "risk_level", "top_driver", "impact", "recommended_action"]
    priority_data = priority[priority_fields].to_dict("records")
    priority_columns = [{"name": c.replace("_", " ").title(), "id": c} for c in priority_fields]
    # Reports are generated for a limited set of high-risk orders. Match them to
    # the active dashboard selection rather than only the top 20 table rows.
    briefs = DATA["briefs"].copy()
    briefs = briefs[briefs["order_id"].astype(str).isin(df["order_id"].astype(str))]
    brief_panel = [html.Div([html.Strong(f"Order {row.order_id}"), html.P(row.brief_text)], className="brief") for row in briefs.itertuples()] or [html.P("No AI brief is available for the current selection.")]
    return kpis, risk_trend, distribution, regional, delivery_fig, scatter, heatmap, notes, forecast_line, forecast_error, supplier_risk, supplier_exposure, actions, drivers, priority_data, priority_columns, brief_panel


@callback(
    Output("live-brief-status", "children"),
    Output("brief-panel", "children", allow_duplicate=True),
    Input("generate-brief-button", "n_clicks"),
    State("priority-table", "selected_rows"),
    State("priority-table", "data"),
    prevent_initial_call=True,
)
def generate_anthropic_brief(n_clicks, selected_rows, table_rows):
    """Generate and persist a real Anthropic brief for the selected order."""
    if not n_clicks or not selected_rows or not table_rows:
        return "Select one priority order, then generate its brief.", no_update

    decision = table_rows[selected_rows[0]]
    orders_df = DATA["orders"]
    high_risk = orders_df[orders_df["final_risk_score"] >= 0.70]
    impact = {
        "revenue_exposure": float(high_risk["total_order_value"].sum()),
        "affected_orders": int(high_risk["order_id"].nunique()),
        "affected_regions": int(high_risk["region"].nunique()),
    }
    try:
        brief_text = generate_live_report(decision, impact)
    except Exception as exc:
        return f"Anthropic could not generate a brief: {exc}", no_update

    new_brief = pd.DataFrame([{
        "order_id": decision["order_id"],
        "brief_text": brief_text,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }])
    DATA["briefs"] = pd.concat([DATA["briefs"], new_brief], ignore_index=True)
    DATA["briefs"] = DATA["briefs"].drop_duplicates(subset=["order_id"], keep="last")
    DATA["briefs"].to_csv(DATA_DIR / "genai_reports.csv", index=False)
    panel = [html.Div([html.Strong(f"Order {decision['order_id']} — Anthropic generated"), html.P(brief_text)], className="brief")]
    return "Anthropic brief generated and saved to the dashboard data.", panel


@callback(
    Output("download-orders", "data"),
    Input("download-button", "n_clicks"),
    Input("date-filter", "start_date"), Input("date-filter", "end_date"), Input("category-filter", "value"),
    Input("region-filter", "value"), Input("mode-filter", "value"), Input("risk-filter", "value"),
    prevent_initial_call=True,
)
def download_filtered_orders(n_clicks, start_date, end_date, categories, regions, modes, levels):
    """Let operations teams export the exact order set behind the dashboard."""
    if not n_clicks:
        return None
    selected = _filtered_orders(start_date, end_date, categories, regions, modes, levels)
    return dcc.send_data_frame(selected.to_csv, "sentinelchain_filtered_orders.csv", index=False)


if __name__ == "__main__":
    raise SystemExit("Run the dashboard with: uvicorn dashboard.server:app --reload")
