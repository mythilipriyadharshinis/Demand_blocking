import pandas as pd

file_path = "Problem_Statement 4.xlsx"
xls = pd.ExcelFile(file_path)

print("Sheets:", xls.sheet_names)

# Load core sheets
property_master = pd.read_excel(xls, sheet_name="Property_Master")
property_daily = pd.read_excel(xls, sheet_name="Property_Daily")
city_demand = pd.read_excel(xls, sheet_name="City_Demand_Signals")
events = pd.read_excel(xls, sheet_name="Events_Calendar")

print("\nShapes:")
print("Property_Master:", property_master.shape)
print("Property_Daily:", property_daily.shape)
print("City_Demand_Signals:", city_demand.shape)
print("Events_Calendar:", events.shape)

print(property_daily.head())
