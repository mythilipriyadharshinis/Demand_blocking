"""
Pipeline config: data paths and column mappings for Excel/DB.
"""
import os

# Paths (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCEL_PATH = os.path.join(PROJECT_ROOT, "Problem_Statement 4.xlsx")

# Excel sheet names
SHEETS = {
    "property_master": "Property_Master",
    "property_daily": "Property_Daily",
    "city_demand": "City_Demand_Signals",
    "events": "Events_Calendar",
    "supplier_reliability": "Supplier_Reliability",
    "room_mapping": "Room_Mapping",  # property available at each supplier (primary source for property→supplier)
}

# Optional: normalize column names if Excel uses different headers
COLUMN_ALIASES = {
    "property_id": ["property_id", "Property_ID", "hotel_id", "Hotel_ID", "Property_Code", "Hotel_Code"],
    "city": ["city", "City"],
    "date": ["date", "Date", "booking_date", "search_date"],
    "occupancy": ["occupancy", "Occupancy", "occupancy_pct"],
    "price": ["price", "Price", "booked_rate", "rate", "avg_rate"],
    "booking_volume": ["booking_volume", "bookings", "Booking_Volume"],
    "demand_index": ["demand_index", "Demand_Index", "demand_signal"],
    "supplier": ["supplier", "Supplier", "Supplier_Name", "SupplierName", "Vendor", "Partner", "Supplier_ID"],
    "cancellation_terms": ["cancellation_terms", "Cancellation_Terms", "cancellation", "Cancellation"],
    "rooms_available": ["rooms_available", "Rooms_Available", "inventory"],
    "sold_out_flag": ["sold_out_flag", "Sold_Out_Flag", "sold_out", "soldout"],
    "popularity_index": ["popularity_index", "Popularity_Index", "popularity"],
    "star_rating": ["star_rating", "Star_Rating", "stars", "rating"],
    "city_tier": ["city_tier", "City_Tier", "tier"],
    "base_inventory_rooms": ["base_inventory_rooms", "Base_Inventory_Rooms", "inventory_rooms", "total_rooms"],
    "city_demand_multiplier": ["city_demand_multiplier", "City_Demand_Multiplier", "city_demand_mult"],
    "weekend_multiplier": ["weekend_multiplier", "Weekend_Multiplier", "weekend_mult"],
    "event_multiplier": ["event_multiplier", "Event_Multiplier", "event_mult"],
    "seasonality": ["seasonality", "Seasonality"],
    "booking_requests": ["booking_requests", "Booking_Requests", "booking_requests_count"],
    "rooms_sold": ["rooms_sold", "Rooms_Sold", "rooms_booked"],
}

# Forecast horizon (days)
FORECAST_DAYS = 14

# Agent blocking logic (ML advises; agent decides)
# Block when: sellout_probability >= BLOCK_MIN_SELLOUT_PROB AND popularity_index >= BLOCK_MIN_POPULARITY_INDEX
# AND (REQUIRE_SUPPLIER_HIGH is False OR supplier_reliability high)
BLOCK_MIN_SELLOUT_PROB = 0.5   # Lower so some decisions appear when ML probs are moderate (raise to 0.7 for stricter)
BLOCK_MIN_POPULARITY_INDEX = 0.5   # Lower so properties with default/missing popularity (1.0) or lower pass
# If True, only block when supplier is present and non-default. If False, skip supplier check (no supplier column in Excel).
REQUIRE_SUPPLIER_HIGH = False
BLOCK_CANDIDATE_MIN_SELLOUT_PROB = 0.7
BLOCK_CANDIDATE_MIN_DEMAND_INDEX = 0.5
