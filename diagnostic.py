# diagnostic.py
import pandas as pd

# Load a few rows to inspect
df = pd.read_csv('data/raw/data.csv', nrows=5)
print("🔍 DATA DIAGNOSTIC")
print(f"Columns: {list(df.columns)}")
print(f"\nTransactionStartTime first value: {df['TransactionStartTime'].iloc[0]}")
print(f"TransactionStartTime dtype: {df['TransactionStartTime'].dtype}")

# Try to convert
try:
    dt = pd.to_datetime(df['TransactionStartTime'].iloc[0])
    print(f"After conversion: {dt}")
    print(f"Has timezone: {dt.tz is not None}")
except Exception as e:
    print(f"Conversion error: {e}")