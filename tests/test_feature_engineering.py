import pandas as pd
import numpy as np
import sys
sys.path.append('src')

from feature_engineering import create_customer_features

def test_basic_functionality():
    """Test the feature engineering function with simple data"""
    print("🧪 TEST 1: Basic Functionality")
    print("-" * 40)
    
    # Create test data
    test_data = pd.DataFrame({
        'CustomerId': ['C001', 'C001', 'C002', 'C002', 'C003'],
        'Amount': [100.0, -50.0, 200.0, 300.0, 15000.0],  # C003 has large transaction
        'TransactionStartTime': [
            '2023-01-01 10:00:00',
            '2023-01-15 14:30:00', 
            '2023-01-10 09:15:00',
            '2023-01-20 16:45:00',
            '2023-02-01 11:20:00'
        ],
        'FraudResult': [0, 0, 1, 0, 0]
    })
    
    print("Test Data:")
    print(test_data)
    print()
    
    # Create features
    features = create_customer_features(test_data, snapshot_date='2023-03-01')
    
    print("\nGenerated Features:")
    print(features)
    
    # Verify calculations
    print("\n✅ VERIFICATIONS:")
    
    # C001 checks
    assert features.loc['C001', 'transaction_count'] == 2, "C001 should have 2 transactions"
    assert features.loc['C001', 'total_amount'] == 50.0, "C001 total: 100 + (-50) = 50"
    assert features.loc['C001', 'negative_count'] == 1, "C001 has 1 negative transaction"
    assert features.loc['C001', 'negative_ratio'] == 0.5, "C001: 1/2 = 0.5 negative ratio"
    
    # C002 checks  
    assert features.loc['C002', 'fraud_count'] == 1, "C002 has 1 fraud"
    
    # C003 checks
    assert features.loc['C003', 'large_txn_count'] == 1, "C003 has 1 large transaction (>10,000)"
    
    print("   All basic tests passed!")
    return True

def test_edge_cases():
    """Test edge cases like single transaction customers"""
    print("\n🧪 TEST 2: Edge Cases")
    print("-" * 40)
    
    # Customer with only 1 transaction
    edge_data = pd.DataFrame({
        'CustomerId': ['Single', 'Multiple', 'Multiple'],
        'Amount': [100.0, 200.0, 300.0],
        'TransactionStartTime': ['2023-01-01', '2023-01-01', '2023-01-02'],
        'FraudResult': [0, 0, 0]
    })
    
    features = create_customer_features(edge_data, snapshot_date='2023-01-03')
    
    print("Edge Case Results:")
    print(features[['transaction_count', 'amount_std', 'tenure_days', 'frequency_per_month']])
    
    # Single transaction customer should have:
    # - amount_std = 0 (filled from NaN)
    # - tenure_days = 0 (same day start and end)
    # - frequency_per_month = transaction_count (since tenure is 0)
    
    assert pd.isna(features.loc['Single', 'amount_std']) == False, "amount_std should not be NaN"
    assert features.loc['Single', 'tenure_days'] == 0, "Single transaction customer tenure should be 0"
    
    print("   Edge case tests passed!")
    return True

def test_your_actual_data():
    """Test with a small sample of your real data"""
    print("\n🧪 TEST 3: Your Actual Data (Small Sample)")
    print("-" * 40)
    
    try:
        # Load a small sample of your data
        df = pd.read_csv('data/raw/data.csv', nrows=1000)  # Only 1000 rows for testing
        print(f"Loaded {len(df)} rows from your data")
        
        # Create features
        features = create_customer_features(df)
        
        print(f"\nCreated features for {len(features)} customers")
        print(f"Feature columns: {list(features.columns)}")
        
        # Quick statistics
        print("\n📊 Quick Statistics:")
        print(f"Average transactions per customer: {features['transaction_count'].mean():.1f}")
        print(f"Average total amount: ${features['total_amount'].mean():.2f}")
        print(f"Customers with fraud: {(features['fraud_count'] > 0).sum()}")
        print(f"Customers with negative transactions: {(features['negative_count'] > 0).sum()}")
        
        print("   Real data test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Error with real data: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("FEATURE ENGINEERING TEST SUITE")
    print("=" * 60)
    
    all_passed = True
    
    # Run tests
    all_passed &= test_basic_functionality()
    all_passed &= test_edge_cases() 
    all_passed &= test_your_actual_data()
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("Your feature engineering function is working correctly.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")
    
    print("=" * 60)

if __name__ == "__main__":
    main()