import pandas as pd
from database.db_connection import get_engine

engine = get_engine()

query = "SELECT * FROM bookings_fact"
df = pd.read_sql(query, engine)

print(df)
