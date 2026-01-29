"""
ML-based sell-out probability model (Excel only).
Target: sold_out_flag from Property_Daily (1 = sold out, 0 = available).
Features: popularity_index, star_rating, city_tier, base_inventory_rooms;
  city_demand_multiplier, weekend_multiplier, event_multiplier, seasonality;
  booking_requests, rooms_available, rooms_sold; day_of_week, month.
Model: GradientBoostingClassifier. Output: sellout_probability in [0, 1].
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
import joblib

from pipeline.config import EXCEL_PATH, FORECAST_DAYS
from pipeline.sense import SenseOutput, run_sense

MODEL_DIR = Path(__file__).resolve().parent / "model_artifacts"
MODEL_PATH = MODEL_DIR / "sellout_model.joblib"
ENCODERS_PATH = MODEL_DIR / "sellout_encoders.joblib"
FEATURE_NAMES_KEY = "feature_names"

# Feature set (spec)
FEATURE_NAMES = [
    "popularity_index", "star_rating", "city_tier", "base_inventory_rooms",
    "city_demand_multiplier", "weekend_multiplier", "event_multiplier", "seasonality",
    "booking_requests", "rooms_available", "rooms_sold",
    "day_of_week", "month",
]


def build_training_data(sense: SenseOutput) -> tuple[pd.DataFrame, pd.Series, dict, list]:
    """
    Build X, y from sense.training_table.
    Target: sold_out_flag (1 = sold out, 0 = available).
    Returns (X, y, encoders_dict, feature_names).
    """
    tt = sense.training_table
    if tt is None or tt.empty:
        return pd.DataFrame(), pd.Series(dtype=float), {}, []
    if "sold_out_flag" not in tt.columns:
        return pd.DataFrame(), pd.Series(dtype=float), {}, []

    df = tt.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["date"].dt.weekday
    if "month" not in df.columns:
        df["month"] = df["date"].dt.month
    for c in FEATURE_NAMES:
        if c not in df.columns:
            df[c] = 1.0 if ("multiplier" in c or c == "seasonality") else (100 if c == "rooms_available" else 0)

    y = df["sold_out_flag"].astype(int)
    X = df[FEATURE_NAMES].copy()
    X = X.fillna({k: 1.0 for k in FEATURE_NAMES if "multiplier" in k or k == "seasonality"})
    X = X.fillna({k: 0 for k in ("booking_requests", "rooms_sold")})
    X = X.fillna({"popularity_index": 1.0, "star_rating": 3.0, "city_tier": 1, "base_inventory_rooms": 50, "rooms_available": 100})
    X = X.fillna(0)
    encoders = {FEATURE_NAMES_KEY: FEATURE_NAMES}
    return X, y, encoders, FEATURE_NAMES


def train(excel_path: Optional[str] = None, save: bool = True) -> GradientBoostingClassifier:
    """Train sell-out classifier on Excel (training_table). Saves model and encoders."""
    path = excel_path or EXCEL_PATH
    sense = run_sense(excel_path=path)
    X, y, encoders, feature_names = build_training_data(sense)
    if X.empty or len(y) < 10:
        raise ValueError(
            "Not enough training data from Excel. Need training_table with sold_out_flag and at least 10 rows."
        )

    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X, y)

    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(encoders, ENCODERS_PATH)
    return model


def load_model() -> tuple[GradientBoostingClassifier, dict, list]:
    """Load trained model and encoders."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run train() first (e.g. POST /pipeline/train)."
        )
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    fn = encoders.get(FEATURE_NAMES_KEY, FEATURE_NAMES)
    return model, encoders, fn


def _last_known_per_property(sense: SenseOutput) -> pd.DataFrame:
    """Last row per property from training_table (for prediction inputs)."""
    tt = sense.training_table
    if tt is None or tt.empty:
        return pd.DataFrame()
    tt = tt.copy()
    tt["date"] = pd.to_datetime(tt["date"])
    return tt.sort_values("date").groupby("property_id", as_index=False).last()


def predict_sellout_probability(
    sense: SenseOutput,
    property_id: str,
    city: str,
    horizon_days: int = FORECAST_DAYS,
    model: Optional[GradientBoostingClassifier] = None,
    encoders: Optional[dict] = None,
    feature_names: Optional[list] = None,
) -> float:
    """
    Predict sell-out probability for a property over the next horizon_days.
    Returns a single probability in [0, 1] (max over forecast days).
    """
    try:
        if model is None or encoders is None or feature_names is None:
            model, encoders, feature_names = load_model()
    except FileNotFoundError:
        return _heuristic_sellout_prob(sense, property_id)

    prop_id = str(property_id)
    last = _last_known_per_property(sense)
    defaults = {
        "popularity_index": 1.0, "star_rating": 3.0, "city_tier": 1, "base_inventory_rooms": 50,
        "city_demand_multiplier": 1.0, "weekend_multiplier": 1.0, "event_multiplier": 1.0, "seasonality": 1.0,
        "booking_requests": 0, "rooms_available": 100, "rooms_sold": 0,
    }
    row = dict(defaults)
    if not last.empty and prop_id in last["property_id"].astype(str).values:
        r = last[last["property_id"].astype(str) == prop_id].iloc[0]
        for k in FEATURE_NAMES:
            if k in r.index and pd.notna(r[k]):
                row[k] = float(r[k])

    # Override multipliers by city from city_demand
    if not sense.city_demand.empty:
        cd = sense.city_demand
        cols = {c: str(c).lower() for c in cd.columns}
        city_col = next((c for c in cd.columns if "city" in cols.get(c, "")), None)
        if city_col:
            match = cd[cd[city_col].astype(str).str.lower() == str(city).lower()]
            if not match.empty:
                for k in ("city_demand_multiplier", "weekend_multiplier", "event_multiplier", "seasonality"):
                    c = next((x for x in cd.columns if k.replace("_", " ") in str(x).lower() or k in str(x).lower()), None)
                    if c and c in match.columns:
                        row[k] = float(match[c].iloc[0])

    from datetime import datetime, timedelta
    today = datetime.now().date()
    probs = []
    for d in range(horizon_days):
        fd = today + timedelta(days=d)
        r = {**row, "day_of_week": fd.weekday(), "month": fd.month}
        X_row = pd.DataFrame([r])[feature_names]
        prob = model.predict_proba(X_row)[0, 1]
        probs.append(float(prob))
    return float(np.clip(max(probs), 0, 1))


def _heuristic_sellout_prob(sense: SenseOutput, property_id: str, lookback_days: int = 90) -> float:
    """Fallback when model not trained: mean sold_out_flag or occupancy >= 95%."""
    tt = sense.training_table
    if tt is not None and not tt.empty and "sold_out_flag" in tt.columns:
        pid = str(property_id)
        sub = tt[tt["property_id"].astype(str) == pid]
        if not sub.empty:
            return float(np.clip(sub["sold_out_flag"].mean(), 0, 1))
    if sense.occupancy_signals.empty:
        return 0.0
    df = sense.occupancy_signals
    pid_series = df["property_id"].astype(str)
    if property_id not in pid_series.values:
        return 0.0
    sub = df[pid_series == property_id].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").tail(lookback_days)
    if sub.empty:
        return 0.0
    return float(np.clip((sub["occupancy"] >= 0.95).mean(), 0, 1))
