"""Centralized configuration for SentinelChain AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env
load_dotenv(PROJECT_ROOT / ".env")

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "dataco_supply_chain.csv"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
SCHEMA_PATH = PROJECT_ROOT / "db" / "schema.sql"
DASHBOARD_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dashboard"

# Reproducibility
RANDOM_STATE = 42

# Data scope
TOP_N_CATEGORIES = 3
TOP_N_REGIONS = 3

# Risk engine weights
RISK_THRESHOLD = 0.70
DISRUPTION_WEIGHT = 0.60
NETWORK_WEIGHT = 0.40

# Risk level thresholds
RISK_LEVEL_LOW = 0.25
RISK_LEVEL_MEDIUM = 0.50
RISK_LEVEL_HIGH = 0.75

# Monitoring
DRIFT_THRESHOLD = 0.15
ROLLING_WINDOW = 30

# Forecasting
FORECAST_TEST_WEEKS = 8
FORECAST_MIN_OBS = 12

# Classification
CLASSIFICATION_TEST_RATIO = 0.20

# Network
SUPPLIERS_PER_CATEGORY = 4
SUPPLIER_TIERS = 3

# Column mappings
DATE_COL_ORDER = "order date (DateOrders)"
DATE_COL_SHIPPING = "shipping date (DateOrders)"
TARGET_RISK = "Late_delivery_risk"
CATEGORY_COL = "Category Name"
REGION_COL = "Order Region"
SHIPPING_MODE_COL = "Shipping Mode"
ORDER_ID_COL = "Order Id"
SALES_COL = "Sales"
QUANTITY_COL = "Order Item Quantity"

# Database
DATABASE_URL = os.getenv("DATABASE_URL", "")
