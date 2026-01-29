"""
Step 3: Decide Demand Blocking Strategy
Decides which properties to block inventory for:
- Block candidates: high demand probability, high sell-out rate, high revenue contribution,
  high cancellation stability, high conversion when available
- Output: property_id, date range, rooms per night, supplier, projected revenue uplift
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

from pipeline.config import (
    FORECAST_DAYS,
    BLOCK_MIN_SELLOUT_PROB,
    BLOCK_MIN_POPULARITY_INDEX,
    REQUIRE_SUPPLIER_HIGH,
    BLOCK_CANDIDATE_MIN_SELLOUT_PROB,
    BLOCK_CANDIDATE_MIN_DEMAND_INDEX,
)
from pipeline.sense import SenseOutput
from pipeline.predict import PredictOutput, PropertyPrediction


@dataclass
class BlockDecision:
    property_id: str
    city: str
    block_start: str  # YYYY-MM-DD
    block_end: str
    rooms_per_night: int
    supplier: str
    projected_revenue_uplift: float
    sell_out_probability: float
    popularity_index: float
    demand_index: float
    reason: str = ""


@dataclass
class DecideOutput:
    """Blocking strategy: list of block decisions."""

    decisions: list[BlockDecision] = field(default_factory=list)
    horizon_days: int = FORECAST_DAYS

    def to_dataframe(self) -> pd.DataFrame:
        if not self.decisions:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "property_id": d.property_id,
                "city": d.city,
                "block_start": d.block_start,
                "block_end": d.block_end,
                "rooms_per_night": d.rooms_per_night,
                "supplier": d.supplier,
                "projected_revenue_uplift": d.projected_revenue_uplift,
                "sell_out_probability": d.sell_out_probability,
                "popularity_index": d.popularity_index,
                "demand_index": d.demand_index,
                "reason": d.reason,
            }
            for d in self.decisions
        ])


def _normalize_property_id(pid: str) -> str:
    """Normalize property_id for matching: '1.0' -> '1' so Excel float matches."""
    s = str(pid).strip()
    try:
        if "." in s and float(s) == int(float(s)):
            return str(int(float(s)))
    except (ValueError, TypeError):
        pass
    return s


def _get_supplier_for_property(sense: SenseOutput, property_id: str) -> str:
    """Resolve supplier from Supplier_Reliability sheet (or property_master fallback)."""
    if sense.supplier_reliability.empty:
        return "Default_Supplier"
    sr = sense.supplier_reliability
    if "property_id" not in sr.columns or "supplier" not in sr.columns:
        return "Default_Supplier"
    pid_norm = _normalize_property_id(property_id)
    match = sr[sr["property_id"].astype(str).apply(_normalize_property_id) == pid_norm]
    if match.empty:
        return "Default_Supplier"
    supplier_val = match["supplier"].iloc[0]
    if pd.isna(supplier_val) or str(supplier_val).strip() == "":
        return "Default_Supplier"
    return str(supplier_val).strip()


def _supplier_reliability_high(sense: SenseOutput, property_id: str) -> bool:
    """True if supplier exists and is not default; optional: favorable cancellation."""
    supplier = _get_supplier_for_property(sense, property_id)
    return bool(supplier and supplier != "Default_Supplier")


def _rooms_to_block(
    sense: SenseOutput,
    predict: PredictOutput,
    property_id: str,
    sell_out_prob: float,
    demand_index: float,
) -> int:
    """
    Heuristic: rooms to block per night.
    Higher sell-out prob and demand -> more rooms. Cap by typical inventory if available.
    """
    # Base: 5–20 rooms scaled by risk
    base = 5
    scale = 15 * (sell_out_prob * 0.6 + demand_index * 0.4)
    rooms = int(np.clip(base + scale, 5, 50))
    # If we have occupancy/inventory in sense, cap by (1 - occupancy) * total_rooms
    return rooms


def _revenue_uplift_heuristic(
    sense: SenseOutput,
    property_id: str,
    rooms_per_night: int,
    horizon_days: int,
    price_inflation_pct: float,
) -> float:
    """Projected revenue uplift from blocking (avoided lost bookings * avg rate)."""
    avg_rate = 5000.0  # default
    if not sense.price_trends.empty:
        pt = sense.price_trends
        pid_series = pt["property_id"].astype(str)
        if property_id in pid_series.values:
            avg_rate = float(pt[pid_series == property_id]["price"].mean())
    # Uplift = rooms * nights * rate * (1 + inflation) * fill_factor
    fill_factor = 0.7
    uplift = rooms_per_night * horizon_days * avg_rate * (1 + price_inflation_pct / 100) * fill_factor
    return round(uplift, 2)


def run_decide(
    sense: SenseOutput,
    predict: PredictOutput,
    horizon_days: int = FORECAST_DAYS,
    min_sell_out_prob: float = BLOCK_MIN_SELLOUT_PROB,
    min_popularity_index: float = BLOCK_MIN_POPULARITY_INDEX,
    require_supplier_high: bool = REQUIRE_SUPPLIER_HIGH,
    min_demand_index: float = BLOCK_CANDIDATE_MIN_DEMAND_INDEX,
    max_candidates: int = 50,
) -> DecideOutput:
    """
    Agent logic: block when
    sellout_probability >= min_sell_out_prob AND popularity_index >= min_popularity_index
    AND (require_supplier_high is False OR supplier_reliability high). ML advises; agent decides.
    """
    block_start = datetime.now().date()
    block_end = block_start + timedelta(days=horizon_days)
    block_start_str = block_start.isoformat()
    block_end_str = block_end.isoformat()

    candidates: list[PropertyPrediction] = []
    for p in predict.predictions:
        if p.sell_out_probability < min_sell_out_prob:
            continue
        if p.popularity_index < min_popularity_index:
            continue
        if require_supplier_high and not _supplier_reliability_high(sense, p.property_id):
            continue
        candidates.append(p)
    candidates = sorted(
        candidates,
        key=lambda p: (p.sell_out_probability, p.popularity_index, p.demand_index),
        reverse=True,
    )[:max_candidates]

    decisions: list[BlockDecision] = []
    for p in candidates:
        supplier = _get_supplier_for_property(sense, p.property_id)
        rooms_per_night = _rooms_to_block(sense, predict, p.property_id, p.sell_out_probability, p.demand_index)
        projected_uplift = _revenue_uplift_heuristic(
            sense, p.property_id, rooms_per_night, horizon_days, p.expected_price_inflation_pct
        )
        reason = (
            f"Block {rooms_per_night} rooms at {p.property_id} ({p.city}): "
            f"sell-out prob {p.sell_out_probability:.0%}, popularity_index {p.popularity_index:.2f}, "
            f"supplier {supplier} (reliability high); projected uplift INR {projected_uplift:,.0f}."
        )
        decisions.append(
            BlockDecision(
                property_id=p.property_id,
                city=p.city,
                block_start=block_start_str,
                block_end=block_end_str,
                rooms_per_night=rooms_per_night,
                supplier=supplier,
                projected_revenue_uplift=projected_uplift,
                sell_out_probability=p.sell_out_probability,
                popularity_index=p.popularity_index,
                demand_index=p.demand_index,
                reason=reason,
            )
        )

    return DecideOutput(decisions=decisions, horizon_days=horizon_days)
