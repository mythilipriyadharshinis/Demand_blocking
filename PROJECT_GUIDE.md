# Agentic AI – Demand Blocking & Rebooking

## What This Project Does

The system **predicts which hotel properties are likely to sell out** in the next 7–14 days and **decides which rooms to block** with suppliers so you don’t lose bookings. It runs in four steps:

1. **Sense** – Load and prepare data from Excel; build a **training table** for ML.
2. **Predict** – Use an **ML model** to predict sell-out probability (and other signals).
3. **Decide** – **Agent logic**: block only when sell-out risk is high, popularity is strong, and supplier reliability is high.
4. **Reserve** – Simulate (or execute) the block with the supplier.

All data comes from **one Excel file** (`Problem_Statement 4.xlsx`). **No database** is used.

---

## Step-by-Step Pipeline

### Step 1: Sense (Data Ingestion)

**Module:** `pipeline/sense.py`

**What it does:**

- Reads **Excel** at `EXCEL_PATH` (default: `Problem_Statement 4.xlsx` in the project root).
- Loads these sheets:
  - **Property_Master** – Property ID, city, supplier, cancellation terms, **popularity_index**, **star_rating**, **city_tier**, **base_inventory_rooms**.
  - **Property_Daily** – Date, property ID, **sold_out_flag** (1 = sold out, 0 = available), **booking_requests**, **rooms_available**, **rooms_sold**, occupancy, price, etc.
  - **City_Demand_Signals** – City-level **city_demand_multiplier**, **weekend_multiplier**, **event_multiplier**, **seasonality**.
  - **Events_Calendar** – Events (used when building demand signals).
- **Data handling:**
  - Column names are normalized via `config.COLUMN_ALIASES` (e.g. `Property_ID` / `hotel_id` → `property_id`).
  - **city_tier** values like `"Tier1"`, `"Tier2"` are converted to numeric (1, 2, …).
  - Multipliers and other numeric fields are coerced with `pd.to_numeric(..., errors="coerce")`; missing values use defaults.
- Derives:
  - **Booking volume trends**, **occupancy signals**, **sell-out patterns**, **price trends**, **supplier reliability**, **current open bookings**.
  - **training_table** – Joined table (Property_Daily + Property_Master + City_Demand + Events) with standardized columns for ML.

**Output:** `SenseOutput` (raw sheets + derived signals + `training_table`). No DB.

---

### Step 2: Predict (ML Sell-Out + Other Signals)

**Modules:** `pipeline/predict.py`, `pipeline/ml_sellout.py`

**What it does:**

- **Sell-out probability (ML):**
  - **Target:** `sold_out_flag` from Property_Daily (1 = sold out, 0 = available). If missing, fallback: occupancy ≥ 95% → 1, else 0.
  - **Model:** `GradientBoostingClassifier` (sklearn). Output: **sellout_probability** in [0, 1] per property over the forecast horizon (max over days).
  - **Features** (from your dataset):
    - **Property strength** (Property_Master): `popularity_index`, `star_rating`, `city_tier`, `base_inventory_rooms`.
    - **City & time** (City_Demand_Signals, Events): `city_demand_multiplier`, `weekend_multiplier`, `event_multiplier`, `seasonality`.
    - **Operational** (Property_Daily): `booking_requests`, `rooms_available`, `rooms_sold`; plus `day_of_week`, `month`.
  - Training uses `sense.training_table`. Model and encoders are saved under `pipeline/model_artifacts/`.
  - If the model is not trained yet, a heuristic (historic sell-out rate or occupancy ≥ 95%) is used.
- **Other signals (rule-based):** demand index, expected booking surge, expected price inflation. **popularity_index** is looked up from Property_Master / training_table.

**Output:** For each property: `property_id`, `city`, `demand_index`, **`sell_out_probability`**, **`popularity_index`**, `expected_booking_surge`, `expected_price_inflation_pct`, and a `reason` string.

---

### Step 3: Decide (Agent Blocking Strategy)

**Module:** `pipeline/decide.py`

**What it does:**

- **ML advises; the agent decides.** Block **only when all** of:
  1. **sellout_probability > 0.7** (`BLOCK_MIN_SELLOUT_PROB`)
  2. **popularity_index > 1.0** (`BLOCK_MIN_POPULARITY_INDEX`)
  3. **supplier_reliability** high (supplier present and non-default; optional bonus for flexible/free cancellation)
- For each **block candidate** it computes:
  - **Block date range** – Today to today + horizon (e.g. 14 days).
  - **Rooms per night** – Heuristic from sell-out prob and demand.
  - **Supplier** – From Property_Master (or `"Default_Supplier"`).
  - **Projected revenue uplift** – From rooms × nights × rate × fill factor.

**Output:** List of **block decisions**: `property_id`, `city`, `block_start`, `block_end`, `rooms_per_night`, `supplier`, `projected_revenue_uplift`, `sell_out_probability`, `popularity_index`, `demand_index`, `reason`.

---

### Step 4: Reserve (Execute Block)

**Module:** `pipeline/reserve.py`

**What it does:**

- For each block decision: “Reserve X rooms from Supplier Y for date range D.”
- **Simulate mode (default):** No external API; creates a **BlockConfirmation** (block_id, property_id, dates, rooms, supplier, rate_type, status) and stores it in memory.
- **Non-simulate:** Placeholder for a real supplier API; still stores the same confirmation.

**Output:** List of **BlockConfirmation** objects. Stored blocks are returned via `GET /blocks`.

---

## Demand Modeling (ML) – Summary

| Item | Description |
|------|-------------|
| **Target** | `sold_out_flag` (1 = sold out, 0 = available). Binary classification. |
| **Model** | `GradientBoostingClassifier`. Output: `sellout_probability` ∈ [0, 1]. |
| **Features** | Property: `popularity_index`, `star_rating`, `city_tier`, `base_inventory_rooms`. City/time: `city_demand_multiplier`, `weekend_multiplier`, `event_multiplier`, `seasonality`. Operational: `booking_requests`, `rooms_available`, `rooms_sold`; `day_of_week`, `month`. |
| **Multipliers** | Used as numeric features; ML captures their effect. Defaults 1.0 when missing. |
| **Train** | `POST /pipeline/train` or `pipeline.ml_sellout.train()`. Artifacts: `pipeline/model_artifacts/sellout_model.joblib`, `sellout_encoders.joblib`. |

---

## Prerequisites

- **Python 3.10+** (or 3.9+ with compatible typing).
- **Excel file:** `Problem_Statement 4.xlsx` in the project root, with sheets:
  - **Property_Master**, **Property_Daily**, **City_Demand_Signals**, **Events_Calendar**
- **Property_Daily** must have either:
  - **sold_out_flag** (1/0), or  
  - **occupancy** (used to derive sell-out when sold_out_flag is missing).
- Column names can vary; `pipeline/config.py` defines **COLUMN_ALIASES** for normalization. Optional columns (popularity_index, city_tier, multipliers, etc.) use defaults when missing.

---

## How to Run

### Option A: Run via API (recommended)

1. **Install dependencies** (from project root):

   ```bash
   pip install -r requirements.txt
   ```

2. **Start the server** (from project root):

   ```bash
   uvicorn api.main:app --reload
   ```

   Server runs at **http://127.0.0.1:8000**.

3. **Train the ML model once** (required before Predict uses ML):

   ```bash
   curl -X POST "http://127.0.0.1:8000/pipeline/train"
   ```

   Or **POST** `http://127.0.0.1:8000/pipeline/train` in browser/Postman.

4. **Run the full pipeline:**

   ```bash
   curl "http://127.0.0.1:8000/pipeline/run?horizon_days=14&simulate_reserve=true"
   ```

   Or open:  
   `http://127.0.0.1:8000/pipeline/run?horizon_days=14&simulate_reserve=true`

   Response includes: `summary`, `predictions`, `decisions`, `blocks_confirmed`.

### Option B: Run in Python (no server)

From project root (e.g. script or notebook):

```python
from pipeline.ml_sellout import train
from pipeline.run_pipeline import run_full_pipeline

# 1. Train ML model once (reads Excel from config EXCEL_PATH)
train(excel_path=None, save=True)

# 2. Run full pipeline
result = run_full_pipeline(
    horizon_days=14,
    rate_type="fixed_negotiated",
    simulate_reserve=True,
)

# 3. Inspect
print(result.summary())
print(result.predict.to_dataframe())
print(result.decide.to_dataframe())
```

---

## How to Validate

### 1. Health check

- **Request:** `GET http://127.0.0.1:8000/`
- **Expect:** `{"status": "Agentic AI system running"}`

### 2. Sense (Excel load)

- **Request:** `GET http://127.0.0.1:8000/pipeline/sense`
- **Validate:** Status 200. JSON has `property_master_rows`, `property_daily_rows`, `city_demand_rows`, `occupancy_signals_rows`, `price_trends_rows`, **`training_table_rows`**. Counts &gt; 0 if Excel has data.

### 3. Train model

- **Request:** `POST http://127.0.0.1:8000/pipeline/train`
- **Validate:** Status 200, e.g. `{"status": "Model trained and saved", "model": "GradientBoostingClassifier"}`.
- If you see “not enough training data”: ensure **Property_Daily** has **sold_out_flag** or **occupancy**, and **training_table** has ≥ 10 rows.

### 4. Predict (ML sell-out + signals)

- **Request:** `GET http://127.0.0.1:8000/pipeline/predict?horizon_days=14`
- **Validate:** Status 200. `predictions` list with `property_id`, `city`, `demand_index`, **`sell_out_probability`**, **`popularity_index`**, `expected_booking_surge`, `expected_price_inflation_pct`, `reason`. `sell_out_probability` ∈ [0, 1].

### 5. Decide (block candidates)

- **Request:** `GET http://127.0.0.1:8000/pipeline/decide?horizon_days=14`
- **Validate:** Status 200. `decisions` list with `property_id`, `block_start`, `block_end`, `rooms_per_night`, `supplier`, `projected_revenue_uplift`, `sell_out_probability`, `popularity_index`. Only properties that satisfy **all** agent rules (sellout &gt; 0.7, popularity &gt; 1.0, supplier high) appear.

### 6. Reserve (execute block)

- **Request:** `POST http://127.0.0.1:8000/pipeline/reserve?simulate=true`
- **Validate:** Status 200. `blocks` list with `block_id`, `property_id`, `block_start`, `block_end`, `rooms_per_night`, `supplier`, `status` (e.g. `"confirmed"`).

### 7. List stored blocks

- **Request:** `GET http://127.0.0.1:8000/blocks`
- **Validate:** Status 200. `blocks` contains confirmations from Reserve (and any earlier ones in the same process).

### 8. Full pipeline in one call

- **Request:** `GET http://127.0.0.1:8000/pipeline/run?horizon_days=14&simulate_reserve=true`
- **Validate:** Status 200. Response has `summary`, `predictions`, `decisions`, `blocks_confirmed`. `summary.predictions_count` = len(predictions), etc.

---

## Quick Validation Checklist

| Step | Endpoint / Action | What to check |
|------|-------------------|----------------|
| Health | `GET /` | `status` = "Agentic AI system running" |
| Sense | `GET /pipeline/sense` | Row counts present, incl. `training_table_rows` |
| Train | `POST /pipeline/train` | 200, “Model trained and saved” |
| Predict | `GET /pipeline/predict` | `predictions` with `sell_out_probability`, `popularity_index` ∈ [0,1] |
| Decide | `GET /pipeline/decide` | `decisions` (only agent-approved properties) |
| Reserve | `POST /pipeline/reserve` | `blocks` with `block_id`, `status` |
| List blocks | `GET /blocks` | Same blocks as last Reserve |
| Full pipeline | `GET /pipeline/run` | `summary` + `predictions` + `decisions` + `blocks_confirmed` |

---

## Config (`pipeline/config.py`)

| Key | Description | Default |
|-----|-------------|---------|
| **EXCEL_PATH** | Path to Excel file | `Problem_Statement 4.xlsx` in project root |
| **FORECAST_DAYS** | Forecast horizon (days) | 14 |
| **BLOCK_MIN_SELLOUT_PROB** | Min sell-out probability to block | 0.7 |
| **BLOCK_MIN_POPULARITY_INDEX** | Min popularity_index to block | 1.0 |
| **COLUMN_ALIASES** | Map standard names → Excel column names | e.g. `property_id`, `sold_out_flag`, `city_tier`, multipliers, etc. |

After changing config, restart the API server if you use it.

---

## API Endpoints Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/pipeline/train` | Train ML sell-out model from Excel (run once) |
| `GET` | `/pipeline/run` | Full pipeline: Sense → Predict → Decide → Reserve |
| `GET` | `/pipeline/sense` | Step 1 only |
| `GET` | `/pipeline/predict` | Step 2 only (ML sell-out probability + signals) |
| `GET` | `/pipeline/decide` | Step 3 only (agent blocking strategy) |
| `POST` | `/pipeline/reserve` | Step 4 only |
| `GET` | `/blocks` | List stored block confirmations |

Start server: `uvicorn api.main:app --reload` (from project root).
