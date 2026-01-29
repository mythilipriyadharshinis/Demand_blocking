# Demand Blocking Pipeline (Agentic AI)

**Sense → Predict (ML) → Decide → Reserve** — Excel only (no DB).

## Steps

| Step | Module | Description |
|------|--------|-------------|
| **1. Sense** | `sense.py` | Ingest from **Excel only** (EXCEL_PATH): Property_Master, Property_Daily, City_Demand_Signals, Events_Calendar; derive occupancy, price trends, supplier. |
| **2. Predict** | `predict.py` + `ml_sellout.py` | **ML sell-out probability** (GradientBoostingClassifier) for 7–14 days; plus demand index, booking surge, price inflation. |
| **3. Decide** | `decide.py` | Choose block candidates; output: `property_id`, date range, rooms per night, supplier, projected revenue uplift. |
| **4. Reserve** | `reserve.py` | Execute block: reserve X rooms from Supplier Y for date range D; store confirmation (simulate or supplier API). |

## Demand modeling (ML)

- **Target**: `sold_out_flag` from Property_Daily (1 = sold out, 0 = inventory available). Binary classification.
- **Model**: `GradientBoostingClassifier` (sklearn). Output: `sellout_probability` in [0, 1] per property+date.
- **Features** (from your dataset):
  - **Property strength** (Property_Master): `popularity_index`, `star_rating`, `city_tier`, `base_inventory_rooms`.
  - **City & time** (City_Demand_Signals, Events): `city_demand_multiplier`, `weekend_multiplier`, `event_multiplier`, `seasonality`.
  - **Operational** (Property_Daily): `booking_requests`, `rooms_available`, `rooms_sold`; plus `day_of_week`, `month`.
- **Multipliers**: Relative demand (e.g. base × city_demand_mult × weekend_mult × event_mult × popularity). ML uses them as features.
- **Train**: `POST /pipeline/train` or `pipeline.ml_sellout.train()`. Artifacts: `pipeline/model_artifacts/sellout_model.joblib`, `sellout_encoders.joblib`.

## Agent logic (Decide)

ML advises; the agent decides. **Block only when**:

- `sellout_probability > 0.7`
- `popularity_index > 1.0`
- `supplier_reliability` high (supplier present, non-default)

Configure: `BLOCK_MIN_SELLOUT_PROB`, `BLOCK_MIN_POPULARITY_INDEX` in `config.py`.

## Config

- **Excel**: `Problem_Statement 4.xlsx` (EXCEL_PATH). Sheets: Property_Master, Property_Daily, City_Demand_Signals, Events_Calendar.
- **Thresholds**: `BLOCK_MIN_SELLOUT_PROB` (0.7), `BLOCK_MIN_POPULARITY_INDEX` (1.0), `FORECAST_DAYS` (14).

## Run full pipeline (Python)

```python
from pipeline.ml_sellout import train
from pipeline.run_pipeline import run_full_pipeline

# 1. Train ML model once (from Excel)
train(excel_path=None, save=True)

# 2. Run pipeline (Excel only)
result = run_full_pipeline(
    horizon_days=14,
    rate_type="fixed_negotiated",
    simulate_reserve=True,
)
print(result.summary())
```

## API (FastAPI)

- `POST /pipeline/train` – Train ML sell-out model from Excel (run once).
- `GET /pipeline/run` – Run Sense → Predict (ML) → Decide → Reserve (params: `horizon_days`, `rate_type`, `simulate_reserve`).
- `GET /pipeline/sense` – Step 1 only (Excel).
- `GET /pipeline/predict` – Step 2 only (ML sell-out probability).
- `GET /pipeline/decide` – Step 3 only.
- `POST /pipeline/reserve` – Step 4 only.
- `GET /blocks` – List stored block confirmations.

Start server: `uvicorn api.main:app --reload` (from project root).
