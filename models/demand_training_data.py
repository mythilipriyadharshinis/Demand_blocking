import pandas as pd
from database.db_connection import get_engine

engine = get_engine()

# Booking history
bookings = pd.read_sql("""
    SELECT hotel_id, city, booking_date, booked_rate
    FROM bookings_fact
""", engine)

# Demand signals
search = pd.read_sql("""
    SELECT hotel_id, search_date, search_count, look_to_book_ratio
    FROM search_demand_fact
""", engine)

# Merge datasets
df = bookings.merge(
    search,
    left_on=["hotel_id", "booking_date"],
    right_on=["hotel_id", "search_date"],
    how="left"
)

print(df.head())
