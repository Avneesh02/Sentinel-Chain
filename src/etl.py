"""Data loading, cleaning, scope selection, and feature engineering."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORY_COL,
    DATA_PROCESSED,
    DATA_RAW,
    DATE_COL_ORDER,
    DATE_COL_SHIPPING,
    ORDER_ID_COL,
    QUANTITY_COL,
    REGION_COL,
    SALES_COL,
    SHIPPING_MODE_COL,
    TARGET_RISK,
    TOP_N_CATEGORIES,
    TOP_N_REGIONS,
)

REQUIRED_COLUMNS = [
    ORDER_ID_COL,
    DATE_COL_ORDER,
    CATEGORY_COL,
    REGION_COL,
    SHIPPING_MODE_COL,
    TARGET_RISK,
    SALES_COL,
    QUANTITY_COL,
    "Days for shipment (scheduled)",
    "Delivery Status",
    "Order Status",
    "Customer Segment",
    "Market",
    "Type",
]


def load_data() -> pd.DataFrame:
    """Load DataCo CSV with clear error if missing."""
    if not DATA_RAW.exists():
        print("ERROR: DataCo dataset not found.")
        print()
        print("Expected:")
        print("data/raw/dataco_supply_chain.csv")
        sys.exit(1)

    df = pd.read_csv(DATA_RAW, encoding="latin-1", low_memory=False)
    print("Dataset loaded successfully")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    return df


def validate_columns(df: pd.DataFrame) -> None:
    """Ensure required columns exist."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing values, types, dates, duplicates, and categoricals."""
    df = df.copy()

    # Strip whitespace from string columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})

    # Parse dates
    df["order_date"] = pd.to_datetime(df[DATE_COL_ORDER], errors="coerce")
    df["shipping_date"] = pd.to_datetime(df[DATE_COL_SHIPPING], errors="coerce")

    date_min = df["order_date"].min()
    date_max = df["order_date"].max()
    print(f"Date range: {date_min.date()} to {date_max.date()}")

    # Remove rows with invalid order dates
    invalid_dates = df["order_date"].isna().sum()
    if invalid_dates > 0:
        print(f"Dropping {invalid_dates} rows with invalid order dates")
        df = df.dropna(subset=["order_date"])

    # Numeric coercion
    numeric_cols = [
        SALES_COL,
        QUANTITY_COL,
        TARGET_RISK,
        "Days for shipment (scheduled)",
        "Days for shipping (real)",
        "Order Item Product Price",
        "Order Item Discount",
        "Order Item Discount Rate",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Target must be 0/1
    df[TARGET_RISK] = df[TARGET_RISK].fillna(0).astype(int).clip(0, 1)

    # Standardize categoricals
    for col in [CATEGORY_COL, REGION_COL, SHIPPING_MODE_COL, "Customer Segment", "Market"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # Remove genuine duplicate records (same order item)
    dup_cols = [ORDER_ID_COL, "Order Item Id"] if "Order Item Id" in df.columns else [ORDER_ID_COL]
    before = len(df)
    df = df.drop_duplicates(subset=dup_cols, keep="first")
    removed = before - len(df)
    if removed > 0:
        print(f"Removed {removed} duplicate records")

    # Clean column names for downstream use
    df["category"] = df[CATEGORY_COL]
    df["region"] = df[REGION_COL]
    df["shipping_mode"] = df[SHIPPING_MODE_COL]
    df["scheduled_shipping_days"] = df["Days for shipment (scheduled)"]
    df["order_value"] = df[SALES_COL]
    df["order_quantity"] = df[QUANTITY_COL]
    df["delivery_status"] = df["Delivery Status"]
    df["late_delivery_risk"] = df[TARGET_RISK]

    return df


def select_scope(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Select top categories and regions by order volume."""
    cat_counts = df.groupby("category").size().sort_values(ascending=False)
    region_counts = df.groupby("region").size().sort_values(ascending=False)

    selected_categories = cat_counts.head(TOP_N_CATEGORIES).index.tolist()
    selected_regions = region_counts.head(TOP_N_REGIONS).index.tolist()

    print("\nSelected categories:")
    for c in selected_categories:
        print(f"  - {c} ({cat_counts[c]:,} orders)")
    print("Reason: highest order volume")

    print("\nSelected regions:")
    for r in selected_regions:
        print(f"  - {r} ({region_counts[r]:,} orders)")
    print("Reason: highest order volume")

    scoped = df[
        df["category"].isin(selected_categories) & df["region"].isin(selected_regions)
    ].copy()

    print(f"\nScoped dataset: {len(scoped):,} rows")
    return scoped, selected_categories, selected_regions


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features available before delivery outcome."""
    df = df.copy()
    df = df.sort_values("order_date").reset_index(drop=True)

    # Temporal features
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_week"] = df["order_date"].dt.isocalendar().week.astype(int)
    df["order_dow"] = df["order_date"].dt.dayofweek
    df["order_quarter"] = df["order_date"].dt.quarter

    # Route key for historical delay rates
    df["route_key"] = (
        df["region"].astype(str)
        + "|"
        + df["shipping_mode"].astype(str)
        + "|"
        + df.get("Order City", df["region"]).astype(str)
    )

    # Historical route delay rate (expanding, shifted to avoid leakage)
    df["historical_route_delay_rate"] = (
        df.groupby("route_key")["late_delivery_risk"]
        .transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
        .fillna(df["late_delivery_risk"].mean())
    )

    # Category delay rate (historical)
    df["historical_category_delay_rate"] = (
        df.groupby("category")["late_delivery_risk"]
        .transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
        .fillna(df["late_delivery_risk"].mean())
    )

    # Regional delay rate (historical)
    df["historical_region_delay_rate"] = (
        df.groupby("region")["late_delivery_risk"]
        .transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
        .fillna(df["late_delivery_risk"].mean())
    )

    # Shipping mode delay rate (historical)
    df["historical_shipping_mode_delay_rate"] = (
        df.groupby("shipping_mode")["late_delivery_risk"]
        .transform(lambda x: x.shift(1).expanding(min_periods=5).mean())
        .fillna(df["late_delivery_risk"].mean())
    )

    # Rolling demand (7-day window, shifted)
    df["rolling_demand_7d"] = (
        df.groupby(["category", "region"])["order_quantity"]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
        .fillna(0)
    )

    # Category demand trend (4-week rolling mean vs prior)
    weekly_demand = (
        df.groupby(["category", "order_year", "order_week"])["order_quantity"]
        .sum()
        .reset_index()
    )
    weekly_demand["category_demand_trend"] = (
        weekly_demand.groupby("category")["order_quantity"]
        .transform(lambda x: x.pct_change(4))
        .fillna(0)
    )
    df = df.merge(
        weekly_demand[["category", "order_year", "order_week", "category_demand_trend"]],
        on=["category", "order_year", "order_week"],
        how="left",
    )
    df["category_demand_trend"] = df["category_demand_trend"].fillna(0)

    # Regional demand trend
    weekly_reg = (
        df.groupby(["region", "order_year", "order_week"])["order_quantity"]
        .sum()
        .reset_index()
    )
    weekly_reg["regional_demand_trend"] = (
        weekly_reg.groupby("region")["order_quantity"]
        .transform(lambda x: x.pct_change(4))
        .fillna(0)
    )
    df = df.merge(
        weekly_reg[["region", "order_year", "order_week", "regional_demand_trend"]],
        on=["region", "order_year", "order_week"],
        how="left",
    )
    df["regional_demand_trend"] = df["regional_demand_trend"].fillna(0)

    # Order value features (known at order time)
    df["log_order_value"] = np.log1p(df["order_value"].clip(lower=0))
    df["discount_rate"] = df.get("Order Item Discount Rate", pd.Series(0, index=df.index)).fillna(0)

    # Concentration features
    cat_share = df.groupby("category").size() / len(df)
    reg_share = df.groupby("region").size() / len(df)
    df["category_concentration"] = df["category"].map(cat_share)
    df["regional_concentration"] = df["region"].map(reg_share)

    # Week identifier for forecasting
    df["week_start"] = df["order_date"] - pd.to_timedelta(df["order_dow"], unit="D")
    df["year_week"] = (
        df["week_start"].dt.isocalendar().year.astype(str)
        + "-W"
        + df["week_start"].dt.isocalendar().week.astype(str).str.zfill(2)
    )

    return df


def save_processed(df: pd.DataFrame, name: str = "orders_processed.parquet") -> Path:
    """Save processed dataframe."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / name
    df.to_parquet(path, index=False)
    return path


def run_etl() -> dict:
    """Execute full ETL pipeline."""
    df = load_data()
    validate_columns(df)
    df = clean_data(df)
    scoped, categories, regions = select_scope(df)
    featured = engineer_features(scoped)
    path = save_processed(featured)
    print(f"\nProcessed data saved to {path}")
    return {
        "df": featured,
        "categories": categories,
        "regions": regions,
        "processed_path": path,
    }
if __name__ == "__main__":
    run_etl()