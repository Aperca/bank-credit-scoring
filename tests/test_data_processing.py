# tests/test_data_processing.py
import pytest
import pandas as pd
import numpy as np
import sys
import os
from sklearn.datasets import make_classification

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
def test_model_trainer_data_split():
    """Test that data is split correctly"""
    print("\n🧪 Testing model trainer data splitting...")
    
    # Create synthetic data
    X, y = make_classification(
        n_samples=1000, n_features=10, 
        n_classes=2, random_state=42
    )
    
    # Create DataFrame
    features = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
    features['is_high_risk'] = y
    
    # Save temporary file
    temp_path = "temp_test_data.csv"
    features.to_csv(temp_path)
    
    # Import trainer
    import sys
    sys.path.append('src')
    from train import CreditRiskModelTrainer
    
    # Create trainer and load data
    trainer = CreditRiskModelTrainer(random_state=42)
    X_train, X_test, y_train, y_test = trainer.load_and_split_data(temp_path)
    
    # Assertions
    assert X_train.shape[0] == 800  # 80% of 1000
    assert X_test.shape[0] == 200   # 20% of 1000
    assert X_train.shape[1] == 10   # 10 features
    assert 'is_high_risk' not in X_train.columns
    
    # Cleanup
    import os
    os.remove(temp_path)
    
    print("✅ Data splitting test passed")
    return True

def test_metrics_calculation():
    """Test metrics calculation logic"""
    print("\n🧪 Testing metrics calculation...")
    
    # Import trainer
    import sys
    sys.path.append('src')
    from train import CreditRiskModelTrainer
    
    trainer = CreditRiskModelTrainer()
    
    # Create test data
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 0, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.1, 0.8, 0.3, 0.7])
    
    # Calculate metrics
    metrics = trainer._calculate_metrics(y_true, y_pred, y_proba)
    
    # Assertions
    assert 'accuracy' in metrics
    assert 'precision' in metrics
    assert 'recall' in metrics
    assert 'f1' in metrics
    assert 'roc_auc' in metrics
    
    # Check values are reasonable
    assert 0 <= metrics['accuracy'] <= 1
    assert 0 <= metrics['roc_auc'] <= 1
    
    print(f"✅ Metrics calculation test passed")
    print(f"   Accuracy: {metrics['accuracy']:.3f}")
    print(f"   ROC-AUC: {metrics['roc_auc']:.3f}")
    
    return True

if __name__ == "__main__":
    print("🧪 Running data processing tests...")
    test_rfm_aggregator_creates_correct_features()
    test_feature_extractor_creates_time_features()
    print("🎉 All basic tests passed!")
    print("=" * 60)
    print("TASK 5: MODEL TRAINING TESTS")
    print("=" * 60)
    
    test_model_trainer_data_split()
    test_metrics_calculation()
    
    print("\n" + "=" * 60)
    print("🎉 TASK 5 TESTS COMPLETED!")
    print("=" * 60)