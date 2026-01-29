# Project Specification – Demand Blocking & Rebooking (Agentic AI)

This document explains the complete project: Excel sheets, input features, ML model, and every calculated term (with examples), step by step.

---

## 1. Project Purpose

The system answers: **“Is this property likely to SELL OUT in the near future?”** and, for high-risk properties, **decides which rooms to block** with which supplier to avoid lost bookings.

- **Data source:** One Excel file only (no database).
- **Pipeline:** Sense → Predict (ML) → Decide → Reserve.

---

## 2. Excel Sheets Included

All data is read from **`Problem_Statement 4.xlsx`** (path configurable in `pipeline/config.py` as `EXCEL_PATH`). The following sheets are used:

| Sheet name (exact in Excel) | Purpose |
|-----------------------------|--------|
| **Property_Master** | Property identifiers, city, and **property strength** (popularity_index, star_rating, city_tier, base_inventory_rooms). Optional: supplier, cancellation_terms. |
| **Property_Daily** | Daily records per property: date, **sold_out_flag** (1/0), occupancy, price, **booking_requests**, **rooms_available**, **rooms_sold**, booking_volume, etc. |
| **City_Demand_Signals** | City-level demand: **city_demand_multiplier**, **weekend_multiplier**, **event_multiplier**, **seasonality** (by city). |
| **Events_Calendar** | Events data; used when building demand signals. |
| **Supplier_Reliability** | Optional: supplier and cancellation terms per property. Used only if Room_Mapping is not present. |
| **Room_Mapping** | **Primary source for “property available at each supplier”:** which supplier offers which property. Columns: property identifier (e.g. Property_ID, Hotel_ID) and supplier name (e.g. Supplier, Vendor). |

Column names in Excel can vary; the code matches them via **`COLUMN_ALIASES`** in `config.py` (e.g. Property_ID / hotel_id, Sold_Out_Flag / sold_out_flag, etc.).

---

## 3. Input Features (by Source)

### 3.1 From Property_Master (property-level, slow-changing)

| Feature | Meaning | Used in |
|--------|---------|--------|
| **property_id** | Unique property/hotel identifier | Everywhere (join key). |
| **city** | City of the property | Predict (demand index, ML city demand); Decide (display). |
| **popularity_index** | How preferred / fast-selling the property is (e.g. > 1 = above average) | ML features; Agent rule (block only if ≥ threshold). |
| **star_rating** | Star rating | ML features. |
| **city_tier** | Tier of city (e.g. Tier1 → 1, Tier2 → 2) | ML features. |
| **base_inventory_rooms** | Total / base room count | ML features. |

### 3.2 From Property_Daily (daily, operational)

| Feature | Meaning | Used in |
|--------|---------|--------|
| **date** | Day of the record | Training table; time-based features. |
| **sold_out_flag** | 1 = sold out (inventory exhausted), 0 = still available | **ML target.** |
| **occupancy** | Occupancy level (e.g. 0–1 or %) | Used to derive sold_out_flag when sold_out_flag column is missing (occupancy ≥ 95% → 1). |
| **price** | Price / rate | Price trends; **projected revenue uplift.** |
| **booking_requests** | Demand attempts | ML features. |
| **rooms_available** | Remaining rooms | ML features. |
| **rooms_sold** | Consumption speed | ML features. |
| **booking_volume** | Bookings (for volume trends) | Demand index; booking surge. |

### 3.3 From City_Demand_Signals (city-level, multipliers)

| Feature | Meaning | Used in |
|--------|---------|--------|
| **city_demand_multiplier** | Overall city demand pressure (e.g. 1.2 = 20% above base) | ML features. |
| **weekend_multiplier** | Weekend vs weekday (e.g. 1.15) | ML features. |
| **event_multiplier** | Event-driven surge (e.g. 1.3) | ML features. |
| **seasonality** | Seasonal factor | ML features. |

### 3.4 From Room_Mapping / Supplier_Reliability

| Source | Feature | Meaning |
|--------|--------|--------|
| **Room_Mapping** | property_id → **supplier** | Which supplier offers the property (primary source). |
| **Supplier_Reliability** | supplier, cancellation_terms | Optional; used if Room_Mapping is missing. |

---

## 4. ML Model – Sell-Out Prediction

### 4.1 What the ML Does

- **Task:** Binary classification.
- **Question:** Will this property sell out on a given day (or in the forecast window)?
- **Output:** **Sell-out probability** in [0, 1] per property (over the next 7–14 days we use the **maximum** probability over those days).

### 4.2 Target (What We Predict)

| Term | Definition | Source |
|------|------------|--------|
| **sold_out_flag** | 1 = hotel sold out (inventory exhausted), 0 = inventory still available | **Property_Daily.** If the column is missing, derived as: 1 when occupancy ≥ 95%, else 0. |

So the model learns: “Given these features, did the property sell out (1) or not (0)?”

### 4.3 Model and Training

- **Algorithm:** **GradientBoostingClassifier** (scikit-learn).
- **Training data:** Built from a **training_table** that joins Property_Daily + Property_Master + City_Demand (+ Events). Each row = one (property_id, date) with target **sold_out_flag** and the features below.
- **Hyperparameters (example):** n_estimators=100, max_depth=4, learning_rate=0.1.
- **Artifacts:** Trained model and encoders saved under `pipeline/model_artifacts/` (e.g. `sellout_model.joblib`, `sellout_encoders.joblib`). Train once via **POST /pipeline/train** or `pipeline.ml_sellout.train()`.

### 4.4 ML Input Features (Same as in Training Table)

| Feature | Description | Example values |
|---------|-------------|----------------|
| **popularity_index** | Property’s relative popularity | 1.0, 1.2 |
| **star_rating** | Star rating | 3, 4, 5 |
| **city_tier** | City tier (numeric) | 1, 2 (Tier1 → 1) |
| **base_inventory_rooms** | Base/total rooms | 50, 100 |
| **city_demand_multiplier** | City demand factor | 1.0, 1.2 |
| **weekend_multiplier** | Weekend factor | 1.0, 1.15 |
| **event_multiplier** | Event factor | 1.0, 1.3 |
| **seasonality** | Seasonality factor | 1.0 |
| **booking_requests** | Booking requests (operational) | 0, 50 |
| **rooms_available** | Rooms left | 10, 100 |
| **rooms_sold** | Rooms sold | 0, 40 |
| **day_of_week** | Day of week (0=Monday) | 0–6 |
| **month** | Month | 1–12 |

For **prediction**, we build the same features for “future” days using the last known values per property (and city multipliers); the model outputs a probability per day, and we take the **max over the horizon** as the property’s sell-out probability.

---

## 5. Calculated Terms – Definitions and Examples

### 5.1 Sell-out probability

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Sell-out probability** | Probability that the property will sell out in the next 7–14 days | **ML:** For each future day in the horizon, build the same feature vector (using last known operational data + date features); run GradientBoostingClassifier `predict_proba`; take **max** over days. If the model is not trained, **fallback:** historic fraction of days where occupancy ≥ 95% (or sold_out_flag = 1) for that property. | 0.82 → “82% chance this property sells out in the horizon.” |

---

### 5.2 Demand index

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Demand index** | 0–1 score for “how strong is demand” for this property/city | (1) **City:** From City_Demand_Signals, take the demand-related column (demand_index / demand_signal) for the property’s city; clip to [0, 1]. (2) **Property:** From booking_volume_trends, this property’s total volume ÷ max volume across all properties; clip to [0, 1]. Final index = max(city value, property value). If both missing, default 0.5. | 0.75 → “Strong demand (city + property volume).” |

---

### 5.3 Popularity index

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Popularity index** | How preferred / fast-selling the property is | Taken from **Property_Master** (or from **training_table** last row per property). No formula; it’s an input. Default 1.0 if missing. | 1.2 → “Property is 20% more popular than baseline.” Used in **agent rule:** block only if popularity_index ≥ threshold (e.g. 0.5 or 1.0). |

---

### 5.4 Expected booking surge

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Expected booking surge** | Multiplier for expected booking volume vs recent baseline | From **booking_volume_trends:** last 30 days for this property. **Recent** = mean of last 7 days; **older** = mean of days before that. Surge = recent / older, clipped to [0.5, 3.0]. If no data, 1.0. | 1.2 → “Expect 20% more bookings than recent baseline.” |

---

### 5.5 Expected price inflation (%)

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Expected price inflation (%)** | Expected price change over the horizon (as a percentage) | From **price_trends:** last 30 days for this property. **Recent** = mean of last 7 days; **older** = mean of earlier days. Inflation = (recent − older) / older, clipped to [−20%, +50%]. If no data, 0. | 5% → “Prices expected to be ~5% higher.” Used in **projected revenue uplift.** |

---

### 5.6 Projected revenue uplift

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Projected revenue uplift** | Extra revenue from blocking (avoided lost bookings × rate × fill) | **Formula:**  
  `uplift = rooms_per_night × horizon_days × avg_rate × (1 + price_inflation_pct / 100) × fill_factor`  
  - **rooms_per_night:** From Decide (heuristic from sell-out prob and demand).  
  - **horizon_days:** e.g. 14.  
  - **avg_rate:** Mean price from **price_trends** for this property; default 5000.  
  - **fill_factor:** 0.7 (assumed occupancy of blocked rooms).  
  Result rounded to 2 decimals. | 4,90,000 → “Blocking is projected to protect ~INR 4.9L revenue.” |

---

### 5.7 Rooms to block (per night)

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Rooms per night** | Number of rooms to block per night for this property | **Heuristic:** base 5 + scale × (0.6 × sell_out_probability + 0.4 × demand_index), scale factor 15; result clipped to [5, 50] rooms. So higher sell-out risk and higher demand → more rooms. | 12 → “Block 12 rooms per night.” |

---

### 5.8 Supplier (per property)

| Term | Definition | How it’s calculated | Example |
|------|------------|---------------------|--------|
| **Supplier** | Supplier with whom to block for this property | **Room_Mapping** sheet (primary): row with this property_id gives supplier name. If missing, **Supplier_Reliability**; then **Property_Master**. Property IDs normalized (e.g. "1" and "1.0" match). If no match, "Default_Supplier". | "Supplier_A" |

---

### 5.9 Agent blocking rules (Decide)

| Rule | Meaning |
|------|--------|
| **Block when** | (1) **Sell-out probability** ≥ `BLOCK_MIN_SELLOUT_PROB` (e.g. 0.5), **and** (2) **Popularity index** ≥ `BLOCK_MIN_POPULARITY_INDEX` (e.g. 0.5), **and** (3) If `REQUIRE_SUPPLIER_HIGH` is True: supplier must be present and non-default; if False, supplier check is skipped. |
| **Effect** | Only properties satisfying all conditions become “block candidates”; then rooms, supplier, and projected revenue uplift are computed for each. |

---

## 6. Step-by-Step Pipeline

### Step 1: Sense (Data ingestion)

1. Read Excel: **Property_Master**, **Property_Daily**, **City_Demand_Signals**, **Events_Calendar**, **Supplier_Reliability**, **Room_Mapping** (sheet names from config).
2. Normalize column names using **COLUMN_ALIASES** (e.g. Property_ID → property_id).
3. Derive: booking_volume_trends, occupancy_signals, sellout_patterns, price_trends, supplier_reliability (from **Room_Mapping** first, then Supplier_Reliability, then Property_Master).
4. Build **training_table:** join Property_Daily + Property_Master + City_Demand (+ Events); one row per (property_id, date) with **sold_out_flag**, **popularity_index**, **star_rating**, **city_tier**, **base_inventory_rooms**, multipliers, **booking_requests**, **rooms_available**, **rooms_sold**, **day_of_week**, **month**.
5. Output: **SenseOutput** (all DataFrames + training_table).

### Step 2: Predict (ML + rule-based signals)

1. Get list of properties (from Property_Master or Property_Daily / booking_volume_trends).
2. For each property:
   - **Sell-out probability:** ML model (GradientBoostingClassifier) on training_table features; max over horizon days; fallback = historic sell-out rate if no model.
   - **Demand index:** City demand + property volume (see §5.2).
   - **Popularity index:** From Property_Master / training_table (see §5.3).
   - **Expected booking surge:** Recent vs older volume (see §5.4).
   - **Expected price inflation (%):** Recent vs older price (see §5.5).
3. Output: **PredictOutput** (list of **PropertyPrediction** per property with all above fields + reason text).

### Step 3: Decide (Agent blocking strategy)

1. Filter **block candidates:** sell_out_probability ≥ min, popularity_index ≥ min, and (if required) supplier reliability high.
2. Sort candidates by (sell_out_probability, popularity_index, demand_index) descending; take top **max_candidates** (e.g. 50).
3. For each candidate:
   - **Block date range:** Today to today + horizon_days.
   - **Rooms per night:** Heuristic (§5.7).
   - **Supplier:** From Room_Mapping / Supplier_Reliability / Property_Master (§5.8).
   - **Projected revenue uplift:** Formula in §5.6.
4. Output: **DecideOutput** (list of **BlockDecision**: property_id, city, block_start, block_end, rooms_per_night, supplier, projected_revenue_uplift, sell_out_probability, popularity_index, demand_index, reason).

### Step 4: Reserve (Execute block)

1. For each block decision: create a **BlockConfirmation** (block_id, property_id, block_start, block_end, rooms_per_night, supplier, rate_type, status).
2. **Simulate mode (default):** No external API; confirmations stored in memory.
3. **Non-simulate:** Placeholder for real supplier API.
4. Output: List of **BlockConfirmation**; stored blocks returned via **GET /blocks**.

---

## 7. Config Summary

| Config key | Meaning | Default |
|------------|--------|--------|
| **EXCEL_PATH** | Path to Excel file | `Problem_Statement 4.xlsx` (project root) |
| **FORECAST_DAYS** | Horizon for predictions and blocks (days) | 14 |
| **BLOCK_MIN_SELLOUT_PROB** | Min sell-out probability to consider for blocking | 0.5 |
| **BLOCK_MIN_POPULARITY_INDEX** | Min popularity index to consider for blocking | 0.5 |
| **REQUIRE_SUPPLIER_HIGH** | If True, block only when supplier is present and non-default | False |
| **COLUMN_ALIASES** | Map logical names (e.g. property_id, sold_out_flag) to possible Excel column names | See `pipeline/config.py` |

---

## 8. Quick Reference – Where Each Term Comes From

| Term | Source / formula |
|------|------------------|
| **sold_out_flag** | Property_Daily (or occupancy ≥ 95%) |
| **Sell-out probability** | ML model (GradientBoostingClassifier) over horizon; fallback = historic sell-out rate |
| **Demand index** | City_Demand_Signals + booking_volume_trends |
| **Popularity index** | Property_Master / training_table |
| **Expected booking surge** | booking_volume_trends (recent vs older) |
| **Expected price inflation (%)** | price_trends (recent vs older) |
| **Projected revenue uplift** | rooms × nights × avg_rate × (1 + inflation) × fill_factor |
| **Rooms to block** | Heuristic from sell_out_probability and demand_index |
| **Supplier** | Room_Mapping → Supplier_Reliability → Property_Master |

This document and the code together define the complete project: sheets, input features, ML, and every calculated term step by step.
