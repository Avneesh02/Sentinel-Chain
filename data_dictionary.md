# SentinelChain AI — Data Dictionary

## Original Dataset Columns (DataCo Smart Supply Chain)

| Original Column | Cleaned Column | Data Type | Meaning | Used By | Feature/Target | Leakage Status |
|---|---|---|---|---|---|---|
| Order Id | order_id | int64 | Unique order identifier | All modules | ID | Safe |
| order date (DateOrders) | order_date | datetime | Order placement date | ETL, Forecasting | Feature | Safe (known at order time) |
| Category Name | category | string | Product category | All modules | Feature | Safe |
| Order Region | region | string | Geographic region | All modules | Feature | Safe |
| Shipping Mode | shipping_mode | string | Shipping method | Risk model, EDA | Feature | Safe |
| Days for shipment (scheduled) | scheduled_shipping_days | float | Planned shipping days | Risk model | Feature | Safe |
| Days for shipping (real) | — | float | Actual shipping days | — | — | **LEAKAGE** — post-delivery |
| Late_delivery_risk | late_delivery_risk | int (0/1) | Late delivery flag | Risk model | **Target** | Safe as target only |
| Delivery Status | delivery_status | string | Delivery outcome | EDA only | — | **LEAKAGE** — post-delivery |
| Sales | order_value | float | Order revenue | Forecasting, Impact | Feature/Target | Safe at order time |
| Order Item Quantity | order_quantity | float | Items ordered | Forecasting | Feature/Target | Safe |
| Benefit per order | — | float | Profit per order | — | — | **LEAKAGE** — derived post-outcome |
| Sales per customer | — | float | Customer sales aggregate | — | — | **LEAKAGE** — post-outcome aggregate |
| Order Profit Per Order | — | float | Order profit | — | — | **LEAKAGE** — post-outcome |
| shipping date (DateOrders) | shipping_date | datetime | Ship date | — | — | **LEAKAGE** — may be unknown at prediction |

## Derived Features

| Feature | Data Type | Meaning | Used By | Leakage Status |
|---|---|---|---|---|
| historical_route_delay_rate | float | Expanding mean of late delivery by route (shifted) | Risk model | Safe — uses only past data |
| historical_category_delay_rate | float | Expanding mean by category (shifted) | Risk model | Safe |
| historical_region_delay_rate | float | Expanding mean by region (shifted) | Risk model | Safe |
| historical_shipping_mode_delay_rate | float | Expanding mean by shipping mode (shifted) | Risk model | Safe |
| rolling_demand_7d | float | 7-day rolling demand (shifted) | Risk model | Safe |
| category_demand_trend | float | 4-week demand change rate | Risk model, Forecasting | Safe |
| regional_demand_trend | float | 4-week regional demand change | Risk model | Safe |
| log_order_value | float | Log-transformed order value | Risk model | Safe |
| discount_rate | float | Order discount rate | Risk model | Safe |
| category_concentration | float | Category share of total orders | Risk model | Safe |
| regional_concentration | float | Region share of total orders | Risk model | Safe |
| order_month, order_dow, order_quarter | int | Calendar features | Risk model, Forecasting | Safe |
| year_week | string | ISO year-week identifier | Forecasting | Safe |
| route_key | string | Composite route identifier | Feature engineering | Safe |

## Leakage Audit Summary

The delivery-risk model predicts `Late_delivery_risk` using information available **before** the delivery outcome is known.

**Excluded columns** (defined in `src/risk_classifier.py` as `LEAKAGE_COLUMNS`):
- Late_delivery_risk (as feature — used only as target)
- Delivery Status
- Days for shipping (real)
- Benefit per order
- Sales per customer
- Order Profit Per Order
- Order Item Profit Ratio
- shipping date (DateOrders)

**Rationale**: These fields either directly encode the delivery outcome or are computed after the order is fulfilled. The model uses scheduled shipping days, historical delay rates (computed from past orders only with shift), shipping mode, category, region, and order-time features.

## Synthetic Network Data

| Column | Meaning | Note |
|---|---|---|
| supplier_id | Synthetic supplier identifier | NOT real supplier data |
| tier | Supply chain tier (1=Assembler, 2=Component, 3=Raw Material) | Synthetic |
| dependency_weight | Inter-supplier dependency strength | Deterministic (RANDOM_STATE=42) |
| propagated_risk | Risk after network propagation | Computed from category risk + network structure |
