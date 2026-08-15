"""Pipeline integration tests."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_RAW, RISK_LEVEL_HIGH, RISK_LEVEL_LOW, RISK_LEVEL_MEDIUM
from src.etl import clean_data, engineer_features, load_data, select_scope, validate_columns
from src.guardrails import validate_facts, validate_risk_values
from src.network import generate_supplier_network, propagate_risk, compute_network_metrics
from src.risk_engine import assign_risk_level, compute_final_risk


@pytest.fixture(scope="module")
def sample_df():
    if not DATA_RAW.exists():
        pytest.skip("Dataset not found at data/raw/dataco_supply_chain.csv")
    df = load_data()
    validate_columns(df)
    df = clean_data(df)
    scoped, cats, regs = select_scope(df)
    return engineer_features(scoped)


class TestCSVValidation:
    def test_csv_exists(self):
        assert DATA_RAW.exists(), "Expected data/raw/dataco_supply_chain.csv"

    def test_required_columns(self, sample_df):
        required = ["Order Id", "Category Name", "Order Region", "Late_delivery_risk"]
        for col in required:
            assert col in sample_df.columns or any(c in sample_df.columns for c in [col])

    def test_row_count(self, sample_df):
        assert len(sample_df) > 1000


class TestDataCleaning:
    def test_date_conversion(self, sample_df):
        assert sample_df["order_date"].notna().all()

    def test_no_all_null_columns(self, sample_df):
        for col in ["category", "region", "order_value"]:
            assert sample_df[col].notna().sum() > 0

    def test_duplicate_handling(self, sample_df):
        dup_cols = ["Order Id", "Order Item Id"] if "Order Item Id" in sample_df.columns else ["Order Id"]
        assert sample_df.duplicated(subset=dup_cols).sum() == 0


class TestRiskEngine:
    def test_risk_score_range(self):
        disruption = pd.Series([0.2, 0.5, 0.8, 1.0])
        network = pd.Series([0.1, 0.4, 0.6, 0.9])
        final = compute_final_risk(disruption, network)
        assert final.min() >= 0
        assert final.max() <= 1

    def test_risk_level_mapping(self):
        assert assign_risk_level(0.1) == "Low"
        assert assign_risk_level(0.3) == "Medium"
        assert assign_risk_level(0.6) == "High"
        assert assign_risk_level(0.9) == "Critical"


class TestNetwork:
    def test_supplier_network_deterministic(self, sample_df):
        cats = sample_df["category"].unique()[:2].tolist()
        regs = sample_df["region"].unique()[:2].tolist()
        s1, g1 = generate_supplier_network(cats, regs, sample_df)
        s2, g2 = generate_supplier_network(cats, regs, sample_df)
        assert len(s1) == len(s2)
        assert g1.number_of_nodes() == g2.number_of_nodes()

    def test_network_propagation(self, sample_df):
        cats = sample_df["category"].unique()[:2].tolist()
        regs = sample_df["region"].unique()[:2].tolist()
        suppliers, G = generate_supplier_network(cats, regs, sample_df)
        metrics = compute_network_metrics(G)
        cat_risk = sample_df.groupby("category")["late_delivery_risk"].mean().to_dict()
        prop = propagate_risk(G, metrics, cat_risk)
        assert prop["propagated_risk"].between(0, 1).all()


class TestGuardrails:
    def test_fact_validation_pass(self):
        text = "Risk score is 0.75 for this order."
        values = {"risk_score": 0.75, "order_value": 500}
        valid, violations = validate_facts(text, values)
        assert valid

    def test_risk_value_validation(self):
        valid, _ = validate_risk_values(0.6, "High")
        assert valid
        valid, msg = validate_risk_values(1.5, "Critical")
        assert not valid


class TestFeatureEngineering:
    def test_historical_features_exist(self, sample_df):
        assert "historical_route_delay_rate" in sample_df.columns
        assert "rolling_demand_7d" in sample_df.columns

    def test_no_leakage_in_features(self, sample_df):
        from src.risk_classifier import LEAKAGE_COLUMNS
        feature_cols = [
            "historical_route_delay_rate", "scheduled_shipping_days",
            "shipping_mode", "category", "region",
        ]
        for col in feature_cols:
            assert col not in LEAKAGE_COLUMNS
