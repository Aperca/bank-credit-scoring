import pandas as pd
import numpy as np
from datetime import datetime

def create_customer_features(transactions_df, snapshot_date=None):
    """
    Creates comprehensive customer features from transaction data
    Includes RFM + behavioral patterns
    
    Parameters:
    -----------
    transactions_df : pandas DataFrame
        Must contain columns: CustomerId, Amount, TransactionStartTime, FraudResult
        
    snapshot_date : datetime or str, optional
        Reference date for recency calculation
        Default: current date
        
    Returns:
    --------
    DataFrame with customer-level features
    """
    
    print("=" * 60)
    print("CREATING CUSTOMER FEATURES")
    print("=" * 60)
    
    # 1. Validate input data
    required_columns = ['CustomerId', 'Amount', 'TransactionStartTime', 'FraudResult']
    missing_cols = [col for col in required_columns if col not in transactions_df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # 2. Make a copy (NEVER modify original data)
    df = transactions_df.copy()
    
    # 3. Handle dates - FIX for your timezone issue
    print("📅 Processing dates...")
    try:
        # Convert to datetime, remove timezone if present
        df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
        
        # Check if timezone-aware and remove timezone
        if df['TransactionStartTime'].dt.tz is not None:
            print("   Removing timezone information...")
            df['TransactionStartTime'] = df['TransactionStartTime'].dt.tz_localize(None)
    except Exception as e:
        raise ValueError(f"Date conversion error: {e}")
    
    # 4. Set snapshot date for recency calculation
    if snapshot_date is None:
        snapshot_date = pd.Timestamp.now()
    else:
        snapshot_date = pd.Timestamp(snapshot_date)
    
    print(f"   Snapshot date: {snapshot_date.date()}")
    
    # 5. Group by CustomerId - THE CORE OPERATION
    print("👥 Grouping transactions by customer...")
    grouped = df.groupby('CustomerId')
    
    # 6. Calculate basic RFM features
    print("📊 Calculating RFM features...")
    
    features = pd.DataFrame({
        # Frequency (F)
        'transaction_count': grouped['Amount'].count(),
        
        # Monetary (M)
        'total_amount': grouped['Amount'].sum(),
        'avg_transaction': grouped['Amount'].mean(),
        'amount_std': grouped['Amount'].std(),
        
        # Fraud history
        'fraud_count': grouped['FraudResult'].sum(),
        
        # Last transaction date (for recency)
        'last_transaction': grouped['TransactionStartTime'].max()
    })
    
    # 7. Calculate Recency (R)
    print("⏰ Calculating recency...")
    features['recency_days'] = (snapshot_date - features['last_transaction']).dt.days
    
    # 8. Calculate tenure (customer lifetime)
    print("📅 Calculating customer tenure...")
    first_purchase = grouped['TransactionStartTime'].min()
    features['tenure_days'] = (features['last_transaction'] - first_purchase).dt.days
    
    # 9. Calculate frequency per month (normalized)
    print("📈 Calculating normalized frequency...")
    # Avoid division by zero for new customers
    features['frequency_per_month'] = np.where(
        features['tenure_days'] > 0,
        features['transaction_count'] / (features['tenure_days'] / 30.0 + 1e-6),  # +1e-6 prevents divide by zero
        features['transaction_count']
    )
    
    # 10. Add behavioral features from YOUR EDA discoveries
    print("🔍 Adding behavioral features...")
    
    # From your discovery: 39.92% negative transactions
    negative_transactions = df[df['Amount'] < 0].groupby('CustomerId')['Amount'].count()
    features['negative_count'] = negative_transactions
    features['negative_ratio'] = negative_transactions / features['transaction_count']
    
    # From your discovery: Large transactions (>$10,000) have 3.03% fraud rate
    large_transactions = df[df['Amount'].abs() > 10000].groupby('CustomerId')['Amount'].count()
    features['large_txn_count'] = large_transactions
    
    # 11. Handle missing values
    print("🧹 Cleaning up missing values...")
    
    # Fill NaN values (occur when customers have no negative/large transactions)
    features['negative_count'] = features['negative_count'].fillna(0)
    features['negative_ratio'] = features['negative_ratio'].fillna(0)
    features['large_txn_count'] = features['large_txn_count'].fillna(0)
    features['amount_std'] = features['amount_std'].fillna(0)  # For customers with 1 transaction
    
    # 12. Drop intermediate column
    features = features.drop('last_transaction', axis=1)
    
    # 13. Final validation
    print("✅ Feature creation complete!")
    print(f"   Created features for {len(features)} customers")
    print(f"   Total features: {len(features.columns)}")
    
    # Show feature summary
    print("\n📋 FEATURE SUMMARY:")
    for i, col in enumerate(features.columns, 1):
        print(f"   {i:2d}. {col}")
    
    return features