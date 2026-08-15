# SentinelChain AI

**Supply Chain Risk Intelligence & Decision Platform**

*From Data to Decisions. From Risk to Resilience.*

---

## Problem

Supply chain disruptions cause delayed deliveries, revenue loss, and operational uncertainty. Organizations need early warning systems that predict risks, explain causes, estimate impact, and recommend actions — not just dashboards showing what already happened.

## Solution

SentinelChain AI transforms historical supply-chain data into predictive risk intelligence. It forecasts demand and revenue, classifies delivery risk, explains predictions with SHAP, propagates risk through a synthetic supplier network, combines signals in a risk engine, generates rule-based decisions, validates facts with AI guardrails, and presents executive-ready insights in an interactive Plotly Dash dashboard.

## Architecture

```
DataCo Dataset → ETL → PostgreSQL
                    ↓
         Predictive Layer (Forecasting + Risk Classification)
                    ↓
         Network Layer (Synthetic Supplier Network + Propagation)
                    ↓
              Risk Engine → Impact Analysis → Decision Layer
                    ↓
         Guardrails → GenAI Reports → Plotly Dash Dashboard
```

## Dataset

[DataCo Smart Supply Chain for Big Data Analysis](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)

Place the CSV at: `data/raw/dataco_supply_chain.csv`

~180K records, 53 features covering orders, products, customers, locations, shipping, delivery, and sales.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with DATABASE_URL and ANTHROPIC_API_KEY (optional)
python run_pipeline.py
pytest
```

## Components

| Module | Purpose |
|---|---|
| `src/etl.py` | Load, clean, scope selection, feature engineering |
| `src/forecasting.py` | Demand & revenue forecasting with model comparison |
| `src/risk_classifier.py` | Delivery-risk classification with leakage audit |
| `src/network.py` | Synthetic supplier network + risk propagation |
| `src/risk_engine.py` | Combine disruption + network risk |
| `src/decision_layer.py` | Rule-based recommendations |
| `src/guardrails.py` | Fact validation for GenAI |
| `src/genai_report.py` | Anthropic-powered risk briefs |
| `src/monitoring.py` | Basic prediction drift monitoring |
| `dashboard/export_for_dashboard.py` | Clean CSV exports for the Plotly Dash app |
| `dashboard/app.py` | Interactive Plotly Dash risk command center |

## Forecasting

- **Baseline**: Seasonal Naive (week × category × region)
- **Candidates**: Ridge Regression, LightGBM
- **Target**: Order quantity (demand) and order value (revenue)
- **Evaluation**: MAE, RMSE, MAPE/sMAPE with time-based split
- Model selected based on validation results (see `models/metrics.json`)

## Risk Classification

- **Target**: `Late_delivery_risk` (binary)
- **Baseline**: Dummy Classifier (stratified)
- **Candidates**: Logistic Regression, Random Forest, XGBoost, LightGBM
- **Evaluation**: ROC-AUC, PR-AUC, Precision, Recall, F1
- Final model selected by validation performance

## Leakage Prevention

The model predicts delivery risk using only pre-outcome information. Excluded columns include `Delivery Status`, `Days for shipping (real)`, `Benefit per order`, and other post-delivery fields. Historical delay rates use expanding windows with shift(1) to prevent look-ahead bias. See `data_dictionary.md` for the full audit.

## SHAP Explainability

`explain_prediction(order_id)` returns the top 3 feature drivers for any order's risk score, generated dynamically from the selected model.

## Synthetic Supplier Network

The DataCo dataset does not contain real supplier hierarchy data. SentinelChain creates a **documented synthetic network** with 3 tiers (Raw Material → Component → Assembler), ~4 suppliers per category, deterministic with `RANDOM_STATE=42`. NetworkX calculates centrality and propagates risk through dependency edges.

## Risk Engine

```
final_risk = 0.60 × disruption_probability + 0.40 × network_score
```

Risk levels: Low (<0.25), Medium (<0.50), High (<0.75), Critical (≥0.75). Business validation confirms higher risk scores correlate with higher observed late-delivery rates.

## Decision Layer

Rule-based recommendations (not ML):
- High route delay → Review alternate route
- High dependency risk → Review alternate sourcing
- High demand + exposure → Inventory/capacity planning

## AI Guardrails

Before GenAI output is stored:
- Every number must exist in structured decision output
- Risk values must be in [0, 1] and consistent with risk level
- Audit trail logged to `audit_log`

## GenAI Reports

Uses Anthropic API (optional) to convert validated structured data into 3-4 sentence executive briefs. Falls back to template when API key is not configured. GenAI never predicts or calculates risk — it only explains provided facts.

## Interactive Dashboard

Run the interactive dashboard after the pipeline:

```bash
uvicorn dashboard.server:app --reload
```

Then open `http://127.0.0.1:8000`. The interactive dashboard is mounted at
`/dashboard/`, and FastAPI documentation is available at `/docs`.

In the Action Center, select a priority order and choose **Generate Anthropic
brief for selected order** to request a live, grounded brief. The result is
saved to `data/processed/dashboard/genai_reports.csv`. This action requires
`ANTHROPIC_API_KEY` in `.env`; it never silently falls back to a template.

The dashboard reads CSVs from `data/processed/dashboard/`:
- `fact_orders.csv` — order-level data with risk scores
- `risk_scores.csv` — risk engine outputs
- `decisions.csv` — recommendations
- `forecast_outputs.csv` — demand/revenue forecasts
- `network_impact.csv` — supplier risk impact
- `genai_reports.csv` — AI-generated briefs

## Results

See `models/metrics.json` for actual model comparison results and `findings.md` for computed business findings.

## Limitations

- DataCo is historical data — not live operational feeds
- Supplier network is **synthetic** — does not represent real relationships
- Monitoring is basic — no automatic retraining or streaming
- GenAI guardrails are lightweight — not production-hardened
- Recommendations are rule-based heuristics
- This is a portfolio/research prototype

## Future Improvements

- Live data ingestion and real supplier master data
- Automated model retraining pipeline
- Production-grade guardrails and human-in-the-loop review
- Real-time alerting integration
- A/B testing of decision rules
