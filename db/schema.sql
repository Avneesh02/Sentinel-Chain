-- SentinelChain AI PostgreSQL Schema
-- Star schema + analytical output tables

-- Dimension: Date
CREATE TABLE IF NOT EXISTS dim_date (
    date_key        DATE PRIMARY KEY,
    year            INT NOT NULL,
    quarter         INT NOT NULL,
    month           INT NOT NULL,
    week            INT NOT NULL,
    day_of_week     INT NOT NULL,
    year_week       VARCHAR(10)
);

-- Dimension: Product
CREATE TABLE IF NOT EXISTS dim_product (
    product_key     SERIAL PRIMARY KEY,
    category        VARCHAR(100) NOT NULL,
    product_name    VARCHAR(255),
    product_price   NUMERIC(12, 2),
    UNIQUE (category, product_name)
);

-- Dimension: Customer Location
CREATE TABLE IF NOT EXISTS dim_customer_location (
    location_key    SERIAL PRIMARY KEY,
    customer_city   VARCHAR(100),
    customer_state  VARCHAR(100),
    customer_country VARCHAR(100),
    customer_segment VARCHAR(50),
    market          VARCHAR(50)
);

-- Dimension: Route
CREATE TABLE IF NOT EXISTS dim_route (
    route_key       SERIAL PRIMARY KEY,
    region          VARCHAR(100) NOT NULL,
    shipping_mode   VARCHAR(50) NOT NULL,
    order_city      VARCHAR(100),
    route_id        VARCHAR(255) UNIQUE NOT NULL
);

-- Dimension: Supplier Network (synthetic)
CREATE TABLE IF NOT EXISTS dim_supplier_network (
    supplier_key    SERIAL PRIMARY KEY,
    supplier_id     VARCHAR(50) UNIQUE NOT NULL,
    supplier_name   VARCHAR(100) NOT NULL,
    tier            INT NOT NULL,
    tier_label      VARCHAR(50) NOT NULL,
    category        VARCHAR(100) NOT NULL,
    region          VARCHAR(100),
    dependency_weight NUMERIC(5, 4) DEFAULT 1.0,
    is_synthetic    BOOLEAN DEFAULT TRUE
);

-- Fact: Orders
CREATE TABLE IF NOT EXISTS fact_orders (
    order_key           SERIAL PRIMARY KEY,
    order_id            BIGINT NOT NULL,
    order_item_id       BIGINT,
    order_date          DATE NOT NULL,
    date_key            DATE REFERENCES dim_date(date_key),
    product_key         INT REFERENCES dim_product(product_key),
    location_key        INT REFERENCES dim_customer_location(location_key),
    route_key           INT REFERENCES dim_route(route_key),
    category            VARCHAR(100),
    region              VARCHAR(100),
    shipping_mode       VARCHAR(50),
    order_quantity      NUMERIC(10, 2),
    order_value         NUMERIC(12, 2),
    scheduled_shipping_days INT,
    late_delivery_risk  INT,
    delivery_status     VARCHAR(50),
    disruption_probability NUMERIC(6, 4),
    network_score       NUMERIC(6, 4),
    final_risk_score    NUMERIC(6, 4),
    risk_level          VARCHAR(20),
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_fact_orders_date ON fact_orders(order_date);
CREATE INDEX IF NOT EXISTS idx_fact_orders_risk ON fact_orders(final_risk_score);
CREATE INDEX IF NOT EXISTS idx_fact_orders_category ON fact_orders(category);

-- Forecast outputs
CREATE TABLE IF NOT EXISTS forecast_outputs (
    forecast_key    SERIAL PRIMARY KEY,
    forecast_type   VARCHAR(20) NOT NULL,
    year_week       VARCHAR(10) NOT NULL,
    category        VARCHAR(100),
    region          VARCHAR(100),
    actual_value    NUMERIC(14, 2),
    forecast_value  NUMERIC(14, 2),
    model_name      VARCHAR(50),
    mae             NUMERIC(12, 4),
    rmse            NUMERIC(12, 4),
    mape            NUMERIC(8, 4),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Risk scores
CREATE TABLE IF NOT EXISTS risk_scores (
    risk_key        SERIAL PRIMARY KEY,
    order_id        BIGINT NOT NULL,
    disruption_probability NUMERIC(6, 4),
    network_score   NUMERIC(6, 4),
    final_risk_score NUMERIC(6, 4),
    risk_level      VARCHAR(20),
    top_driver      VARCHAR(100),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Decisions
CREATE TABLE IF NOT EXISTS decisions (
    decision_key    SERIAL PRIMARY KEY,
    order_id        BIGINT NOT NULL,
    risk_score      NUMERIC(6, 4),
    risk_level      VARCHAR(20),
    top_driver      VARCHAR(100),
    impact_summary  TEXT,
    recommended_action VARCHAR(255),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Audit log (guardrails)
CREATE TABLE IF NOT EXISTS audit_log (
    audit_key       SERIAL PRIMARY KEY,
    order_id        BIGINT,
    risk_score      NUMERIC(6, 4),
    risk_level      VARCHAR(20),
    top_driver      VARCHAR(100),
    recommended_action VARCHAR(255),
    supporting_values JSONB,
    generated_explanation TEXT,
    validation_status VARCHAR(20),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- GenAI reports
CREATE TABLE IF NOT EXISTS genai_reports (
    report_key      SERIAL PRIMARY KEY,
    order_id        BIGINT NOT NULL,
    brief_text      TEXT NOT NULL,
    generated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Monitoring results
CREATE TABLE IF NOT EXISTS monitoring_results (
    monitor_key     SERIAL PRIMARY KEY,
    metric_name     VARCHAR(50),
    prediction      NUMERIC(12, 4),
    actual          NUMERIC(12, 4),
    error_value     NUMERIC(12, 4),
    rolling_error   NUMERIC(12, 4),
    drift_flag      BOOLEAN DEFAULT FALSE,
    recorded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Network impact
CREATE TABLE IF NOT EXISTS network_impact (
    impact_key      SERIAL PRIMARY KEY,
    supplier_id     VARCHAR(50),
    category        VARCHAR(100),
    centrality_score NUMERIC(8, 6),
    propagated_risk NUMERIC(6, 4),
    affected_orders INT,
    revenue_exposure NUMERIC(14, 2),
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
