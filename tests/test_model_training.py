import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

def test_data_preparation():
    """Test data loading and splitting"""
    print("🧪 Testing data preparation...")
    
    # Create synthetic data
    X, y = make_classification(
        n_samples=1000, n_features=5,
        n_classes=2, random_state=42
    )
    
    # Create DataFrame
    features = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(5)])
    features['is_high_risk'] = y
    
    # Save temporary file
    temp_path = "temp_test_data.csv"
    features.to_csv(temp_path)
    
    # Import trainer
    from train import CreditRiskModelTrainer
    
    # Create trainer and load data
    trainer = CreditRiskModelTrainer(random_state=42)
    X_train, X_test, y_train, y_test = trainer.load_and_prepare_data(temp_path, test_size=0.2)
    
    # Assertions
    assert X_train.shape[0] == 800  # 80% of 1000
    assert X_test.shape[0] == 200   # 20% of 1000
    assert 'is_high_risk' not in X_train.columns
    
    # Cleanup
    os.remove(temp_path)
    
    print("✅ Data preparation test passed")
    return True

def test_metrics_calculation():
    """Test metrics calculation logic"""
    print("\n🧪 Testing metrics calculation...")
    
    from train import CreditRiskModelTrainer
    
    trainer = CreditRiskModelTrainer()
    
    # Create test predictions
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 0, 1, 0, 1])  # One false negative
    y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.1, 0.8, 0.3, 0.7])
    
    # Calculate metrics
    metrics = trainer._calculate_metrics(y_true, y_pred, y_proba)
    
    # Check all metrics are present
    required_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    for metric in required_metrics:
        assert metric in metrics, f"Missing metric: {metric}"
    
    # Check values are reasonable
    assert 0 <= metrics['accuracy'] <= 1
    assert 0 <= metrics['roc_auc'] <= 1
    
    print(f"✅ Metrics calculation test passed")
    print(f"   Accuracy: {metrics['accuracy']:.3f}")
    print(f"   ROC-AUC: {metrics['roc_auc']:.3f}")
    
    return True

def test_model_comparison():
    """Test model comparison logic"""
    print("\n🧪 Testing model comparison...")
    
    from train import CreditRiskModelTrainer
    
    trainer = CreditRiskModelTrainer()
    
    # Mock results
    results = {
        'Model1': (None, {'roc_auc': 0.85, 'f1': 0.80, 'accuracy': 0.82}),
        'Model2': (None, {'roc_auc': 0.90, 'f1': 0.85, 'accuracy': 0.87}),
        'Model3': (None, {'roc_auc': 0.88, 'f1': 0.82, 'accuracy': 0.84})
    }
    
    # Compare models
    comparison_df = trainer.compare_models(results)
    
    # Check that Model2 is best (highest ROC-AUC)
    assert comparison_df.iloc[0]['Model'] == 'Model2'
    assert comparison_df.iloc[0]['ROC-AUC'] == 0.90
    
    print("✅ Model comparison test passed")
    return True

def main():
    """Run all model training tests"""
    print("=" * 60)
    print("TASK 5: MODEL TRAINING TESTS")
    print("=" * 60)
    
    all_passed = True
    
    all_passed &= test_data_preparation()
    all_passed &= test_metrics_calculation()
    all_passed &= test_model_comparison()
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 ALL MODEL TRAINING TESTS PASSED!")
    else:
        print("⚠️  Some tests failed")
    
    print("=" * 60)

if __name__ == "__main__":
    main()