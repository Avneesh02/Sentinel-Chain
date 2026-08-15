"""Synthetic supplier dependency network and risk propagation."""

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    RANDOM_STATE,
    SUPPLIERS_PER_CATEGORY,
    SUPPLIER_TIERS,
)

TIER_LABELS = {3: "Raw Material", 2: "Component", 1: "Assembler"}


def generate_supplier_network(
    categories: list[str],
    regions: list[str],
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, nx.DiGraph]:
    """
    Create a deterministic synthetic supplier dependency network.

    The DataCo dataset does NOT contain real multi-tier supplier data.
    This network is synthetic and documented as such.
    """
    rng = np.random.RandomState(RANDOM_STATE)
    suppliers = []
    edges = []

    for cat in categories:
        cat_volume = df[df["category"] == cat]["order_quantity"].sum()
        primary_region = (
            df[df["category"] == cat]["region"]
            .value_counts()
            .index[0]
            if len(df[df["category"] == cat]) > 0
            else regions[0]
        )

        tier3_suppliers = []
        tier2_suppliers = []
        tier1_suppliers = []

        for tier in range(SUPPLIER_TIERS, 0, -1):
            for i in range(SUPPLIERS_PER_CATEGORY):
                sid = f"SUP-{cat[:3].upper()}-T{tier}-{i+1:02d}"
                # Weight based on category volume and tier
                base_weight = cat_volume / (len(categories) * 1000)
                weight = round(min(1.0, base_weight * (4 - tier) * 0.1 + rng.uniform(0.1, 0.3)), 4)

                suppliers.append({
                    "supplier_id": sid,
                    "supplier_name": f"{TIER_LABELS[tier]} Supplier {i+1} ({cat})",
                    "tier": tier,
                    "tier_label": TIER_LABELS[tier],
                    "category": cat,
                    "region": primary_region,
                    "dependency_weight": weight,
                    "is_synthetic": True,
                })

                if tier == 3:
                    tier3_suppliers.append(sid)
                elif tier == 2:
                    tier2_suppliers.append(sid)
                else:
                    tier1_suppliers.append(sid)

        # Tier 3 -> Tier 2 dependencies
        for t3 in tier3_suppliers:
            for t2 in tier2_suppliers:
                w = round(rng.uniform(0.3, 0.8), 4)
                edges.append({"source": t3, "target": t2, "weight": w})

        # Tier 2 -> Tier 1 dependencies
        for t2 in tier2_suppliers:
            for t1 in tier1_suppliers:
                w = round(rng.uniform(0.4, 0.9), 4)
                edges.append({"source": t2, "target": t1, "weight": w})

    suppliers_df = pd.DataFrame(suppliers)
    edges_df = pd.DataFrame(edges)

    G = nx.DiGraph()
    for _, row in suppliers_df.iterrows():
        G.add_node(
            row["supplier_id"],
            **row.to_dict(),
        )
    for _, row in edges_df.iterrows():
        G.add_edge(row["source"], row["target"], weight=row["weight"])

    print(f"\nSynthetic supplier network: {G.number_of_nodes()} suppliers, {G.number_of_edges()} dependencies")
    print("(Network is synthetic — not real supplier data)")

    return suppliers_df, G


def compute_network_metrics(G: nx.DiGraph) -> pd.DataFrame:
    """Calculate centrality and importance metrics."""
    degree_cent = nx.degree_centrality(G)
    betweenness_cent = nx.betweenness_centrality(G, weight="weight")

    metrics = []
    for node in G.nodes():
        data = G.nodes[node]
        in_weight = sum(d["weight"] for _, _, d in G.in_edges(node, data=True))
        out_weight = sum(d["weight"] for _, _, d in G.out_edges(node, data=True))
        metrics.append({
            "supplier_id": node,
            "supplier_name": data.get("supplier_name", node),
            "tier": data.get("tier"),
            "category": data.get("category"),
            "degree_centrality": round(degree_cent.get(node, 0), 6),
            "betweenness_centrality": round(betweenness_cent.get(node, 0), 6),
            "in_dependency_weight": round(in_weight, 4),
            "out_dependency_weight": round(out_weight, 4),
            "supplier_importance": round(
                0.4 * degree_cent.get(node, 0)
                + 0.4 * betweenness_cent.get(node, 0)
                + 0.2 * min(1.0, in_weight / 5),
                6,
            ),
        })

    return pd.DataFrame(metrics).sort_values("supplier_importance", ascending=False)


def propagate_risk(
    G: nx.DiGraph,
    supplier_metrics: pd.DataFrame,
    category_risk: dict[str, float],
) -> pd.DataFrame:
    """
    Propagate risk through supplier network.

    High-risk supplier -> dependent supplier -> product category -> orders -> revenue
    """
    node_risk = {}
    for node in G.nodes():
        cat = G.nodes[node].get("category", "")
        base_risk = category_risk.get(cat, 0.3)
        importance = supplier_metrics.loc[
            supplier_metrics["supplier_id"] == node, "supplier_importance"
        ].values
        importance = importance[0] if len(importance) else 0.1
        node_risk[node] = min(1.0, base_risk * (0.5 + 0.5 * importance))

    # Propagate upstream to downstream (tier 3 risk flows to tier 1)
    for _ in range(SUPPLIER_TIERS):
        new_risk = node_risk.copy()
        for u, v, data in G.edges(data=True):
            w = data.get("weight", 0.5)
            propagated = node_risk[u] * w * 0.6
            new_risk[v] = min(1.0, new_risk[v] + propagated)
        node_risk = new_risk

    results = []
    for node, risk in node_risk.items():
        data = G.nodes[node]
        results.append({
            "supplier_id": node,
            "supplier_name": data.get("supplier_name"),
            "category": data.get("category"),
            "tier": data.get("tier"),
            "base_risk": round(category_risk.get(data.get("category", ""), 0.3), 4),
            "propagated_risk": round(risk, 4),
            "network_risk": round(risk, 4),
        })

    return pd.DataFrame(results)


def map_orders_to_network_risk(
    df: pd.DataFrame,
    propagation_df: pd.DataFrame,
) -> pd.DataFrame:
    """Map category-level network risk to individual orders."""
    cat_risk = (
        propagation_df.groupby("category")["propagated_risk"]
        .mean()
        .to_dict()
    )
    order_risk = df[[
        "Order Id", "category", "region", "order_value"
    ]].drop_duplicates(subset=["Order Id"]).copy()
    order_risk.columns = ["order_id", "category", "region", "order_value"]
    order_risk["network_score"] = order_risk["category"].map(cat_risk).fillna(0.3)
    return order_risk


def compute_network_impact(
    df: pd.DataFrame,
    propagation_df: pd.DataFrame,
    supplier_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate affected products, orders, and revenue exposure."""
    impacts = []
    for _, supplier in propagation_df.iterrows():
        cat = supplier["category"]
        cat_orders = df[df["category"] == cat]
        impacts.append({
            "supplier_id": supplier["supplier_id"],
            "category": cat,
            "centrality_score": supplier_metrics.loc[
                supplier_metrics["supplier_id"] == supplier["supplier_id"],
                "supplier_importance",
            ].values[0] if len(supplier_metrics) else 0,
            "propagated_risk": supplier["propagated_risk"],
            "affected_orders": len(cat_orders),
            "revenue_exposure": round(cat_orders["order_value"].sum(), 2),
        })
    return pd.DataFrame(impacts)


def run_network_analysis(
    df: pd.DataFrame,
    categories: list[str],
    regions: list[str],
    category_risk: dict[str, float] | None = None,
) -> dict:
    """Full network analysis pipeline."""
    if category_risk is None:
        category_risk = (
            df.groupby("category")["late_delivery_risk"]
            .mean()
            .to_dict()
        )

    suppliers_df, G = generate_supplier_network(categories, regions, df)
    metrics_df = compute_network_metrics(G)
    propagation_df = propagate_risk(G, metrics_df, category_risk)
    order_network = map_orders_to_network_risk(df, propagation_df)
    impact_df = compute_network_impact(df, propagation_df, metrics_df)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    suppliers_df.to_parquet(DATA_PROCESSED / "suppliers.parquet", index=False)
    propagation_df.to_parquet(DATA_PROCESSED / "network_risk.parquet", index=False)

    return {
        "suppliers": suppliers_df,
        "graph": G,
        "metrics": metrics_df,
        "propagation": propagation_df,
        "order_network": order_network,
        "impact": impact_df,
    }
