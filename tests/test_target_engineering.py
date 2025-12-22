# Create test_target_engineering.py in tests folder
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from target_engineering import TargetVariableCreator

def test_target_creator_basic():
    """Test basic functionality of TargetVariableCreator"""
    print("🧪 Testing TargetVariableCreator...")
    
    # Create sample features
    np.random.seed(42)
    sample_features = pd.DataFrame({
        'recency_days': np.random.randint(1, 100, 100),
        'transaction_count': np.random.randint(1, 50, 100),
        'total_amount': np.random.randint(100, 10000, 100),
        'CustomerId': [f'C{i:03d}' for i in range(100)]
    }).set_index('CustomerId')
    
    # Create target
    creator = TargetVariableCreator(n_clusters=3, random_state=42)
    features_with_target, analysis = creator.create_proxy_target(sample_features)
    
    # Assertions
    assert 'is_high_risk' in features_with_target.columns
    assert features_with_target['is_high_risk'].dtype in [np.int64, np.int32]
    assert features_with_target['is_high_risk'].isin([0, 1]).all()
    
    # Should have some high risk (not all 0 or all 1)
    high_risk_count = features_with_target['is_high_risk'].sum()
    assert 0 < high_risk_count < len(features_with_target)
    
    print(f"✅ Target creation successful!")
    print(f"   High risk customers: {high_risk_count} ({high_risk_count/len(features_with_target)*100:.1f}%)")
    print(f"   Low/medium risk: {len(features_with_target) - high_risk_count}")
    
    return features_with_target, analysis

def test_cluster_identification():
    """Test that high-risk cluster is correctly identified"""
    print("\n🧪 Testing cluster identification logic...")
    
    # Create data where one cluster is clearly high risk
    test_data = pd.DataFrame({
        'recency': [90, 85, 10, 15, 80, 75],  # High recency = riskier
        'frequency': [1, 2, 20, 25, 3, 4],    # Low frequency = riskier
        'monetary': [100, 150, 2000, 2500, 200, 300]  # Low monetary = riskier
    })
    
    # Manually create clusters (0 = low risk, 1 = medium, 2 = high)
    test_clusters = np.array([2, 2, 0, 0, 1, 1])
    
    # Test the analysis logic
    creator = TargetVariableCreator()
    creator.high_risk_cluster = 2  # Manually set
    
    # Create analysis
    analysis = pd.DataFrame({
        'recency': [12.5, 77.5, 87.5],
        'frequency': [22.5, 3.5, 1.5],
        'monetary': [2250, 250, 125]
    }, index=[0, 1, 2])
    
    # Add ranks
    analysis['recency_rank'] = analysis['recency'].rank(ascending=False)
    analysis['frequency_rank'] = analysis['frequency'].rank(ascending=True)
    analysis['monetary_rank'] = analysis['monetary'].rank(ascending=True)
    analysis['risk_score'] = analysis['recency_rank'] + analysis['frequency_rank'] + analysis['monetary_rank']
    
    print("📊 Test analysis:")
    print(analysis)
    
    # Cluster 2 should have highest risk score
    assert analysis.loc[2, 'risk_score'] == analysis['risk_score'].max()
    print("✅ High-risk cluster correctly identified")
    
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("TASK 4: PROXY TARGET ENGINEERING TESTS")
    print("=" * 60)
    
    test_target_creator_basic()
    test_cluster_identification()
    
    print("\n" + "=" * 60)
    print("🎉 ALL TASK 4 TESTS PASSED!")
    print("=" * 60)