from sqlalchemy import create_engine

SERVER = "YOUR_SERVER_NAME"
DATABASE = "AgenticAI_Travel"
USERNAME = "your_sql_username"
PASSWORD = "your_sql_password"

connection_string = (
    f"mssql+pyodbc://{USERNAME}:{PASSWORD}@{SERVER}/{DATABASE}"
    "?driver=ODBC+Driver+17+for+SQL+Server"
)

engine = create_engine(connection_string)

def get_engine():
    return engine
