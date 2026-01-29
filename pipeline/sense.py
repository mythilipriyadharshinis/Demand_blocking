"""
Step 1: Sense (Data Ingestion)
Ingests historical booking volume, occupancy, sell-out patterns, price trends,
supplier reliability, and current open bookings.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

from pipeline.config import EXCEL_PATH, SHEETS, PROJECT_ROOT, COLUMN_ALIASES


def _normalize_col(df: pd.DataFrame, possible_names: list[str]) -> Optional[str]:
    """Return first matching column name from dataframe (case-insensitive)."""
    cols_lower = {c.lower(): c for c in df.columns}
    for name in possible_names:
        if name.lower() in cols_lower:
            return cols_lower[name.lower()]
    return None


def _safe_read_excel(path: str, sheet: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(path, sheet_name=sheet)
    except Exception:
        return pd.DataFrame()


@dataclass
class SenseOutput:
    """Unified output of the Sense step."""

    property_master: pd.DataFrame = field(default_factory=pd.DataFrame)
    property_daily: pd.DataFrame = field(default_factory=pd.DataFrame)
    city_demand: pd.DataFrame = field(default_factory=pd.DataFrame)
    events: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Optional DB-sourced (if engine available)
    bookings_fact: pd.DataFrame = field(default_factory=pd.DataFrame)
    search_demand: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Derived: historical booking volume trends (per property/date)
    booking_volume_trends: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Historic occupancy signals (from property_daily or derived)
    occupancy_signals: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Historic sell-out patterns (days where occupancy >= threshold)
    sellout_patterns: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Daily/weekly price movement per property
    price_trends: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Supplier + cancellation (from property_master if present)
    supplier_reliability: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Current open/confirmed bookings snapshot
    current_open_bookings: pd.DataFrame = field(default_factory=pd.DataFrame)
    # ML training table: Property_Daily + Property_Master + City_Demand + Events, standardized columns
    training_table: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        return {
            "property_master_rows": len(self.property_master),
            "property_daily_rows": len(self.property_daily),
            "city_demand_rows": len(self.city_demand),
            "events_rows": len(self.events),
            "supplier_reliability_rows": len(self.supplier_reliability),
            "booking_volume_trends_rows": len(self.booking_volume_trends),
            "occupancy_signals_rows": len(self.occupancy_signals),
            "sellout_patterns_rows": len(self.sellout_patterns),
            "price_trends_rows": len(self.price_trends),
            "training_table_rows": len(self.training_table),
        }


def _derive_booking_volume_trends(property_daily: pd.DataFrame) -> pd.DataFrame:
    """Historical booking volume trends (per property, date) from Excel only."""
    if property_daily.empty:
        return pd.DataFrame()
    date_col = _normalize_col(property_daily, ["date", "Date", "booking_date"])
    pid_col = _normalize_col(property_daily, ["property_id", "Property_ID", "hotel_id"])
    vol_col = _normalize_col(property_daily, ["booking_volume", "bookings", "Booking_Volume"])
    if not date_col or not pid_col:
        return pd.DataFrame()
    out = property_daily[[pid_col, date_col]].copy()
    out.columns = ["property_id", "date"]
    if vol_col:
        out["booking_volume"] = property_daily[vol_col]
    else:
        out["booking_volume"] = 1
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"])
    return out.groupby([out["property_id"].astype(str), out["date"].dt.date]).agg(
        booking_volume=("booking_volume", "sum")
    ).reset_index()


def _derive_occupancy(property_daily: pd.DataFrame) -> pd.DataFrame:
    """Occupancy signals from Property_Daily."""
    if property_daily.empty:
        return pd.DataFrame()
    occ_col = _normalize_col(property_daily, ["occupancy", "Occupancy", "occupancy_pct"])
    date_col = _normalize_col(property_daily, ["date", "Date"])
    pid_col = _normalize_col(property_daily, ["property_id", "Property_ID", "hotel_id"])
    if not all([occ_col, date_col, pid_col]):
        return pd.DataFrame()
    out = property_daily[[pid_col, date_col, occ_col]].copy()
    out.columns = ["property_id", "date", "occupancy"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out.dropna(subset=["date"])


def _derive_sellout_patterns(occupancy_signals: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Days where occupancy >= threshold (sell-out)."""
    if occupancy_signals.empty or "occupancy" not in occupancy_signals.columns:
        return pd.DataFrame()
    sold = occupancy_signals[occupancy_signals["occupancy"] >= threshold].copy()
    sold["sold_out"] = True
    return sold


def _derive_price_trends(property_daily: pd.DataFrame) -> pd.DataFrame:
    """Daily price movement per property (Excel only)."""
    if property_daily.empty:
        return pd.DataFrame()
    price_col = _normalize_col(property_daily, ["price", "Price", "booked_rate", "rate", "avg_rate"])
    date_col = _normalize_col(property_daily, ["date", "Date"])
    pid_col = _normalize_col(property_daily, ["property_id", "Property_ID", "hotel_id"])
    if not (price_col and date_col and pid_col):
        return pd.DataFrame()
    out = property_daily[[pid_col, date_col, price_col]].copy()
    out.columns = ["property_id", "date", "price"]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out.dropna(subset=["date", "price"])


def _alias(col_key: str) -> list[str]:
    return COLUMN_ALIASES.get(col_key, [col_key])


def _build_training_table(
    property_daily: pd.DataFrame,
    property_master: pd.DataFrame,
    city_demand: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join Property_Daily + Property_Master + City_Demand + Events with standardized columns
    for ML: sold_out_flag (target), popularity_index, star_rating, city_tier, base_inventory_rooms,
    city_demand_multiplier, weekend_multiplier, event_multiplier, seasonality,
    booking_requests, rooms_available, rooms_sold.
    """
    if property_daily.empty:
        return pd.DataFrame()
    date_col = _normalize_col(property_daily, _alias("date"))
    pid_col = _normalize_col(property_daily, _alias("property_id"))
    if not date_col or not pid_col:
        return pd.DataFrame()

    pd_ = property_daily.copy()
    pd_["property_id"] = pd_[pid_col].astype(str)
    pd_["date"] = pd.to_datetime(pd_[date_col], errors="coerce")
    pd_ = pd_.dropna(subset=["date"])
    out = pd_[["property_id", "date"]].drop_duplicates()

    # Target: sold_out_flag (1 = sold out, 0 = available)
    flag_col = _normalize_col(property_daily, _alias("sold_out_flag"))
    if flag_col:
        tmp = pd_[["property_id", "date", flag_col]].drop_duplicates(["property_id", "date"]).rename(columns={flag_col: "sold_out_flag"})
        out = out.merge(tmp, on=["property_id", "date"], how="left")
        out["sold_out_flag"] = pd.to_numeric(out["sold_out_flag"], errors="coerce").fillna(0).astype(int).clip(0, 1)
    else:
        occ_col = _normalize_col(property_daily, _alias("occupancy"))
        if occ_col:
            tmp = pd_[["property_id", "date", occ_col]].drop_duplicates(["property_id", "date"])
            tmp["sold_out_flag"] = (tmp[occ_col] >= 0.95).astype(int)
            out = out.merge(tmp[["property_id", "date", "sold_out_flag"]], on=["property_id", "date"], how="left")
        else:
            out["sold_out_flag"] = 0

    # Operational: booking_requests, rooms_available, rooms_sold
    for col_key, default in [("booking_requests", 0), ("rooms_available", 100), ("rooms_sold", 0)]:
        c = _normalize_col(property_daily, _alias(col_key))
        if c:
            tmp = pd_[["property_id", "date", c]].drop_duplicates(["property_id", "date"]).rename(columns={c: col_key})
            out = out.merge(tmp, on=["property_id", "date"], how="left")
            out[col_key] = pd.to_numeric(out[col_key], errors="coerce").fillna(default)
        else:
            out[col_key] = default

    # Property_Master: popularity_index, star_rating, city_tier, base_inventory_rooms, city
    pid_pm = _normalize_col(property_master, _alias("property_id")) if not property_master.empty else None
    city_pm = _normalize_col(property_master, _alias("city")) if not property_master.empty else None
    defaults = {"popularity_index": 1.0, "star_rating": 3.0, "city_tier": 1, "base_inventory_rooms": 50}
    if property_master.empty or not pid_pm:
        out["city"] = "Unknown"
        for k, v in defaults.items():
            out[k] = v
    else:
        pm = property_master.copy()
        pm["property_id"] = pm[pid_pm].astype(str)
        pm["city"] = pm[city_pm].astype(str) if city_pm else "Unknown"
        for col_key, default in defaults.items():
            c = _normalize_col(property_master, _alias(col_key))
            if not c:
                pm[col_key] = default
                continue
            s = pm[c]
            if col_key == "city_tier":
                # e.g. "Tier1" -> 1, "Tier2" -> 2; strip "Tier" prefix then coerce (no-op if already numeric)
                s = s.astype(str).str.replace(r"(?i)tier\s*", "", regex=True).str.strip()
            pm[col_key] = pd.to_numeric(s, errors="coerce").fillna(default)
        pm = pm[["property_id", "city", "popularity_index", "star_rating", "city_tier", "base_inventory_rooms"]].drop_duplicates("property_id")
        out = out.merge(pm, on="property_id", how="left")
        for col_key, default in defaults.items():
            out[col_key] = pd.to_numeric(out[col_key], errors="coerce").fillna(default)
        out["city"] = out["city"].fillna("Unknown").astype(str)

    # City_Demand: city_demand_multiplier, weekend_multiplier, event_multiplier, seasonality
    cc = _normalize_col(city_demand, _alias("city")) if not city_demand.empty else None
    mult_defaults = {"city_demand_multiplier": 1.0, "weekend_multiplier": 1.0, "event_multiplier": 1.0, "seasonality": 1.0}
    for col_key, default in mult_defaults.items():
        if city_demand.empty or not cc:
            out[col_key] = default
            continue
        c = _normalize_col(city_demand, _alias(col_key))
        if not c:
            out[col_key] = default
            continue
        cd = city_demand.copy()
        cd["_city"] = cd[cc].astype(str).str.lower()
        cd["_val"] = pd.to_numeric(cd[c], errors="coerce").fillna(default)
        demand_map = cd.set_index("_city")["_val"].to_dict()
        out[col_key] = out["city"].str.lower().map(demand_map).fillna(default)

    out["day_of_week"] = pd.to_datetime(out["date"]).dt.weekday
    out["month"] = pd.to_datetime(out["date"]).dt.month
    return out


def _normalize_property_id_for_match(pid: str) -> str:
    """Normalize property_id for matching: strip, and '1.0' -> '1' so Excel float matches."""
    s = str(pid).strip()
    try:
        if "." in s and float(s) == int(float(s)):
            return str(int(float(s)))
    except (ValueError, TypeError):
        pass
    return s


def _load_room_mapping(path: str) -> pd.DataFrame:
    """Load Room_Mapping sheet: property available at each supplier. Primary source for property_id → supplier."""
    sheet_name = SHEETS.get("room_mapping", "Room_Mapping")
    df = _safe_read_excel(path, sheet_name)
    if df.empty:
        return pd.DataFrame()
    pid_col = _normalize_col(df, COLUMN_ALIASES["property_id"])
    if not pid_col:
        pid_col = next((c for c in df.columns if "property" in str(c).lower() or "hotel" in str(c).lower() or "id" in str(c).lower()), None)
    sup_col = _normalize_col(df, COLUMN_ALIASES["supplier"])
    if not sup_col:
        sup_col = next((c for c in df.columns if "supplier" in str(c).lower() or "vendor" in str(c).lower() or "partner" in str(c).lower()), None)
    if not pid_col or not sup_col:
        return pd.DataFrame()
    out = df[[pid_col, sup_col]].copy()
    out = out.rename(columns={pid_col: "property_id", sup_col: "supplier"})
    out["supplier"] = out["supplier"].astype(str).str.strip()
    out = out[out["supplier"].str.len() > 0].dropna(subset=["supplier"])
    if out.empty:
        return pd.DataFrame()
    out["property_id"] = out["property_id"].apply(lambda x: _normalize_property_id_for_match(x))
    out = out.drop_duplicates(subset=["property_id"], keep="first")
    return out


def _load_supplier_reliability(path: str) -> pd.DataFrame:
    """Load Supplier_Reliability sheet and normalize to property_id, supplier, cancellation_terms."""
    sheet_name = SHEETS.get("supplier_reliability", "Supplier_Reliability")
    df = _safe_read_excel(path, sheet_name)
    if df.empty:
        return pd.DataFrame()
    pid_col = _normalize_col(df, COLUMN_ALIASES["property_id"])
    sup_col = _normalize_col(df, COLUMN_ALIASES["supplier"])
    if not sup_col:
        sup_col = next((c for c in df.columns if "supplier" in str(c).lower() or "vendor" in str(c).lower() or "partner" in str(c).lower()), None)
    cancel_col = _normalize_col(df, COLUMN_ALIASES["cancellation_terms"])
    if not pid_col:
        return pd.DataFrame()
    cols = [pid_col]
    if sup_col:
        cols.append(sup_col)
    if cancel_col:
        cols.append(cancel_col)
    out = df[cols].drop_duplicates()
    out = out.rename(columns={pid_col: "property_id"})
    if sup_col:
        out = out.rename(columns={sup_col: "supplier"})
    else:
        out["supplier"] = "Default_Supplier"
    if cancel_col:
        out = out.rename(columns={cancel_col: "cancellation_terms"})
    out["property_id"] = out["property_id"].apply(lambda x: _normalize_property_id_for_match(x))
    return out


def _derive_supplier_reliability_from_master(property_master: pd.DataFrame) -> pd.DataFrame:
    """Supplier + cancellation terms from Property_Master (fallback when no Supplier_Reliability sheet)."""
    if property_master.empty:
        return pd.DataFrame()
    pid_col = _normalize_col(property_master, ["property_id", "Property_ID", "hotel_id"])
    sup_col = _normalize_col(property_master, ["supplier", "Supplier"])
    cancel_col = _normalize_col(property_master, ["cancellation_terms", "Cancellation_Terms"])
    cols = [c for c in [pid_col, sup_col, cancel_col] if c]
    if not cols:
        return pd.DataFrame()
    out = property_master[cols].drop_duplicates()
    if pid_col:
        out = out.rename(columns={pid_col: "property_id"})
    if sup_col:
        out = out.rename(columns={sup_col: "supplier"})
    if cancel_col:
        out = out.rename(columns={cancel_col: "cancellation_terms"})
    return out


def run_sense(excel_path: Optional[str] = None) -> SenseOutput:
    """
    Run Sense step: load all inputs from Excel (EXCEL_PATH) and derive signals.
    No DB connection used.
    """
    path = excel_path or EXCEL_PATH
    out = SenseOutput()

    out.property_master = _safe_read_excel(path, SHEETS["property_master"])
    out.property_daily = _safe_read_excel(path, SHEETS["property_daily"])
    out.city_demand = _safe_read_excel(path, SHEETS["city_demand"])
    out.events = _safe_read_excel(path, SHEETS["events"])

    out.booking_volume_trends = _derive_booking_volume_trends(out.property_daily)
    out.occupancy_signals = _derive_occupancy(out.property_daily)
    out.sellout_patterns = _derive_sellout_patterns(out.occupancy_signals)
    out.price_trends = _derive_price_trends(out.property_daily)
    # Supplier data: Room_Mapping (property at each supplier) first; then Supplier_Reliability; then Property_Master
    out.supplier_reliability = _load_room_mapping(path)
    if out.supplier_reliability.empty:
        out.supplier_reliability = _load_supplier_reliability(path)
    if out.supplier_reliability.empty:
        out.supplier_reliability = _derive_supplier_reliability_from_master(out.property_master)
    out.training_table = _build_training_table(
        out.property_daily, out.property_master, out.city_demand, out.events
    )
    if not out.property_daily.empty:
        date_col = _normalize_col(out.property_daily, ["date", "Date"])
        if date_col:
            out.current_open_bookings = out.property_daily.sort_values(date_col, ascending=False).head(500)

    return out
