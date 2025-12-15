# tests/test_data_processing.py
import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from data_processing import RFMAggregator, FeatureExtractor

def test_rfm_aggregator_creates_correct_features():
    """Test RFMAggregator creates expected RFM features"""
    # Arrange
    test_data = pd.DataFrame({
        'CustomerId': ['C001', 'C001', 'C002'],
        'Amount': [1000, 2000, 3000],
        'TransactionStartTime': pd.date_range('2023-01-01', periods=3),
        'FraudResult': [0, 0, 1],
        'ProductCategory': ['financial_services', 'airtime', 'financial_services']
    })
    
    aggregator = RFMAggregator(snapshot_date=pd.Timestamp('2023-02-01'))
    
    # Act
    result = aggregator.transform(test_data)
    
    # Assert
    assert len(result) == 2, "Should have 2 unique customers"
    assert 'transaction_count' in result.columns
    assert 'total_amount' in result.columns
    assert 'recency_days' in result.columns
    assert 'frequency_per_month' in result.columns
    assert 'fraud_count' in result.columns
    
    # Check specific values
    assert result.loc['C001', 'transaction_count'] == 2
    assert result.loc['C002', 'fraud_count'] == 1
    
    print("✅ test_rfm_aggregator_creates_correct_features passed")

def test_feature_extractor_creates_time_features():
    """Test FeatureExtractor creates time-based features"""
    # Arrange
    test_data = pd.DataFrame({
        'TransactionStartTime': [
            '2023-01-01 14:30:00', 
            '2023-01-02 09:15:00',
            '2023-01-07 20:45:00'  # Saturday
        ],
        'Amount': [1000, -500, 20000],
        'ProductCategory': ['financial_services', 'airtime', 'financial_services']
    })
    
    extractor = FeatureExtractor()
    
    # Act
    result = extractor.transform(test_data)
    
    # Assert
    assert 'transaction_hour' in result.columns
    assert 'transaction_dayofweek' in result.columns
    assert 'is_weekend' in result.columns
    assert 'is_negative' in result.columns
    assert 'is_large' in result.columns
    assert 'is_financial' in result.columns
    
    # Check specific logic
    assert result.loc[0, 'transaction_hour'] == 14
    assert result.loc[1, 'is_negative'] == 1  # -500 is negative
    assert result.loc[2, 'is_large'] == 1  # 20000 is large
    assert result.loc[2, 'is_weekend'] == 1  # Saturday is weekend
    
    print("✅ test_feature_extractor_creates_time_features passed")

def test_pipeline_integration():
    """Test the complete pipeline works end-to-end"""
    # This is a more advanced test - we'll keep it simple
    print("📝 Note: Complete pipeline test would require more setup")
    print("   We'll implement this after confirming basic functionality")

if __name__ == "__main__":
    print("🧪 Running data processing tests...")
    test_rfm_aggregator_creates_correct_features()
    test_feature_extractor_creates_time_features()
    print("🎉 All basic tests passed!")