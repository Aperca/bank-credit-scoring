# Create test_fix.py
import pandas as pd
import numpy as np
from src.data_processing import RFMAggregator

# Create test data with timezone-aware datetime (simulating your actual data)
test_data = pd.DataFrame({
    'CustomerId': ['C001', 'C001', 'C002', 'C002'],
    'Amount': [1000, -500, 20000, 300],
    'TransactionStartTime': pd.date_range('2023-01-01', periods=4).tz_localize('UTC'),  # Timezone-aware!
    'FraudResult': [0, 0, 1, 0],
    'ProductCategory': ['financial_services', 'airtime', 'financial_services', 'utility_bill']
})

print("🧪 Testing timezone fix...")
print(f"Data types: {test_data['TransactionStartTime'].dtype}")

# Create aggregator
aggregator = RFMAggregator(snapshot_date='2023-12-01')

try:
    result = aggregator.transform(test_data)
    print(f"✅ SUCCESS! Created features for {len(result)} customers")
    print(f"Features: {list(result.columns)}")
    print(f"Recency days sample: {result['recency_days'].head()}")
except Exception as e:
    print(f"❌ ERROR: {e}")