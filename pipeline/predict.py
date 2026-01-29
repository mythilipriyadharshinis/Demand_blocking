"""
Step 2: Predict Demand Spike & Sell-out Risk
Predicts for the next 7–14 days:
- Demand index (per city and property)
- Sell-out probability
- Expected booking volume surge
- Expected price inflation trend
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from pipeline.config import FORECAST_DAYS
from pipeline.sense import SenseOutput


@dataclass
class PropertyPrediction:
    property_id: str
    city: str
    demand_index: float
    sell_out_probability: float
    popularity_index: float
    expected_booking_surge: float
    expected_price_inflation_pct: float
    horizon_days: int
    reason: str = ""


@dataclass
class PredictOutput:
    """Predictions for next 7–14 days."""

    predictions: list[PropertyPrediction] = field(default_factory=list)
    forecast_start: datetime = field(default_factory=datetime.now)
    forecast_end: datetime = field(default_factory=lambda: datetime.now() + timedelta(days=FORECAST_DAYS))
    horizon_days: int = FORECAST_DAYS

    def to_dataframe(self) -> pd.DataFrame:
        if not self.predictions:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "property_id": p.property_id,
                "city": p.city,
                "demand_index": p.demand_index,
                "sell_out_probability": p.sell_out_probability,
                "popularity_index": p.popularity_index,
                "expected_booking_surge": p.expected_booking_surge,
                "expected_price_inflation_pct": p.expected_price_inflation_pct,
                "reason": p.reason,
            }
            for p in self.predictions
        ])


def _get_property_city_map(sense: SenseOutput) -> pd.DataFrame:
    """property_id -> city from property_master or city_demand."""
    if not sense.property_master.empty:
        pid = None
        city = None
        for c in sense.property_master.columns:
            if str(c).lower() in ("property_id", "hotel_id", "property id"):
                pid = c
            if str(c).lower() in ("city", "City"):
                city = c
        if pid and city:
            return sense.property_master[[pid, city]].drop_duplicates().rename(columns={pid: "property_id", city: "city"})
    if not sense.city_demand.empty:
        city_col = next((c for c in sense.city_demand.columns if "city" in str(c).lower()), None)
        # If city_demand has property-level we need property_id; else we only have city-level demand
        pid_col = next((c for c in sense.city_demand.columns if "property" in str(c).lower() or "hotel" in str(c).lower()), None)
        if city_col and pid_col:
            return sense.city_demand[[pid_col, city_col]].drop_duplicates().rename(columns={pid_col: "property_id", city_col: "city"})
    return pd.DataFrame()


def _sellout_probability_ml(
    sense: SenseOutput,
    property_id: str,
    city: str,
    horizon_days: int,
) -> float:
    """Predict sell-out probability using ML model (GradientBoostingClassifier). Falls back to heuristic if model not trained."""
    try:
        from pipeline.ml_sellout import predict_sellout_probability
        return predict_sellout_probability(sense, property_id, city, horizon_days=horizon_days)
    except Exception:
        return _sellout_probability_from_history(sense, property_id)


def _get_popularity_index(sense: SenseOutput, property_id: str) -> float:
    """Popularity index from training_table (last per property) or property_master. Default 1.0."""
    pid = str(property_id)
    if sense.training_table is not None and not sense.training_table.empty and "popularity_index" in sense.training_table.columns:
        sub = sense.training_table[sense.training_table["property_id"].astype(str) == pid].copy()
        if not sub.empty and "date" in sub.columns:
            sub["date"] = pd.to_datetime(sub["date"], errors="coerce")
            sub = sub.dropna(subset=["date"]).sort_values("date")
            if not sub.empty:
                return float(sub.iloc[-1]["popularity_index"])
    if not sense.property_master.empty:
        pm = sense.property_master
        pid_c = next((c for c in pm.columns if "property" in str(c).lower() or "hotel" in str(c).lower()), None)
        pop_c = next((c for c in pm.columns if "popularity" in str(c).lower()), None)
        if pid_c and pop_c:
            match = pm[pm[pid_c].astype(str) == pid]
            if not match.empty:
                return float(match[pop_c].iloc[0])
    return 1.0


def _sellout_probability_from_history(
    sense: SenseOutput,
    property_id: str,
    lookback_days: int = 90,
) -> float:
    """Fallback: estimate sell-out probability from historic occupancy (no ML)."""
    if sense.occupancy_signals.empty:
        return 0.0
    df = sense.occupancy_signals
    if "property_id" not in df.columns:
        return 0.0
    pid_series = df["property_id"].astype(str)
    if property_id not in pid_series.values:
        return 0.0
    sub = df[pid_series == property_id].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").tail(lookback_days)
    if sub.empty:
        return 0.0
    sold_out_pct = (sub["occupancy"] >= 0.95).mean()
    return float(np.clip(sold_out_pct, 0, 1))


def _demand_index_from_city_and_property(
    sense: SenseOutput,
    property_id: str,
    city: str,
) -> float:
    """Demand index 0–1 from city_demand and/or property_daily volume."""
    idx = 0.0
    # City-level demand signal
    if not sense.city_demand.empty:
        cd = sense.city_demand
        city_col = next((c for c in cd.columns if "city" in str(c).lower()), None)
        dem_col = next((c for c in cd.columns if "demand" in str(c).lower() or "index" in str(c).lower() or "signal" in str(c).lower()), None)
        if city_col and dem_col:
            match = cd[cd[city_col].astype(str).str.lower() == str(city).lower()]
            if not match.empty:
                val = match[dem_col].iloc[0]
                try:
                    idx = float(np.clip(float(val), 0, 1))
                except (TypeError, ValueError):
                    idx = 0.5
    # Property-level: use booking volume trend relative to max
    if not sense.booking_volume_trends.empty:
        bv = sense.booking_volume_trends
        pid_series = bv["property_id"].astype(str)
        if property_id in pid_series.values:
            prop_vol = bv[pid_series == property_id]["booking_volume"].sum()
            total_max = bv.groupby("property_id")["booking_volume"].sum().max()
            if total_max and total_max > 0:
                rel = prop_vol / total_max
                idx = max(idx, float(np.clip(rel, 0, 1)))
    return idx if idx > 0 else 0.5


def _expected_booking_surge(sense: SenseOutput, property_id: str, horizon_days: int) -> float:
    """Multiplier for expected booking volume vs baseline (e.g. 1.2 = 20% surge)."""
    if sense.booking_volume_trends.empty:
        return 1.0
    bv = sense.booking_volume_trends
    pid_series = bv["property_id"].astype(str)
    if property_id not in pid_series.values:
        return 1.0
    sub = bv[pid_series == property_id]
    if "date" in sub.columns:
        sub = sub.copy()
        sub["date"] = pd.to_datetime(sub["date"])
        sub = sub.sort_values("date").tail(30)
    recent = sub["booking_volume"].mean() if not sub.empty else 0
    older = sub["booking_volume"].iloc[:-7].mean() if len(sub) > 7 else recent
    if older and older > 0:
        return float(np.clip(recent / older, 0.5, 3.0))
    return 1.0


def _expected_price_inflation(sense: SenseOutput, property_id: str, horizon_days: int) -> float:
    """Expected price change in next horizon (as decimal, e.g. 0.05 = 5% inflation)."""
    if sense.price_trends.empty:
        return 0.0
    pt = sense.price_trends
    pid_series = pt["property_id"].astype(str)
    if property_id not in pid_series.values:
        return 0.0
    sub = pt[pid_series == property_id].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").tail(30)
    if len(sub) < 2:
        return 0.0
    recent_avg = sub["price"].tail(7).mean()
    older_avg = sub["price"].iloc[:-7].mean()
    if older_avg and older_avg > 0:
        return float(np.clip((recent_avg - older_avg) / older_avg, -0.2, 0.5))
    return 0.0


def run_predict(sense: SenseOutput, horizon_days: int = FORECAST_DAYS) -> PredictOutput:
    """
    Run Predict step: for each property (from sense), compute demand index,
    sell-out probability, expected booking surge, and price inflation.
    """
    prop_city = _get_property_city_map(sense)
    # If no property_master, build property list from property_daily / booking_volume_trends
    if prop_city.empty and not sense.property_daily.empty:
        pid_col = next((c for c in sense.property_daily.columns if "property" in str(c).lower() or "hotel" in str(c).lower()), None)
        city_col = next((c for c in sense.property_daily.columns if "city" in str(c).lower()), None)
        if pid_col:
            prop_city = sense.property_daily[[pid_col]].drop_duplicates()
            prop_city = prop_city.rename(columns={pid_col: "property_id"})
            prop_city["city"] = sense.property_daily[city_col].mode().iloc[0] if city_col else "Unknown"
    if prop_city.empty and not sense.booking_volume_trends.empty:
        prop_city = sense.booking_volume_trends[["property_id"]].drop_duplicates()
        prop_city["city"] = "Unknown"

    predictions: list[PropertyPrediction] = []
    for _, row in prop_city.iterrows():
        pid = str(row["property_id"])
        city = str(row.get("city", "Unknown"))
        demand_index = _demand_index_from_city_and_property(sense, pid, city)
        sell_out_prob = _sellout_probability_ml(sense, pid, city, horizon_days)
        popularity_index = _get_popularity_index(sense, pid)
        surge = _expected_booking_surge(sense, pid, horizon_days)
        inflation = _expected_price_inflation(sense, pid, horizon_days)
        reason = (
            f"Property {pid} in {city}: {sell_out_prob:.0%} sell-out probability in next {horizon_days} days "
            f"(ML); popularity_index {popularity_index:.2f}, demand index {demand_index:.2f}."
        )
        predictions.append(
            PropertyPrediction(
                property_id=pid,
                city=city,
                demand_index=demand_index,
                sell_out_probability=sell_out_prob,
                popularity_index=popularity_index,
                expected_booking_surge=surge,
                expected_price_inflation_pct=inflation * 100,
                horizon_days=horizon_days,
                reason=reason,
            )
        )

    return PredictOutput(
        predictions=predictions,
        forecast_start=datetime.now(),
        forecast_end=datetime.now() + timedelta(days=horizon_days),
        horizon_days=horizon_days,
    )
