"""
data_processing.py - Task 3: Feature Engineering Pipeline
Transforms raw transaction data into model-ready features
"""
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

class RFMAggregator(BaseEstimator, TransformerMixin):
    """Aggregate transaction data to customer-level RFM features"""
    
    def __init__(self, snapshot_date=None):
        # Make snapshot_date timezone-naive to match the data
        if snapshot_date is None:
            self.snapshot_date = pd.Timestamp.now().replace(tzinfo=None)
        else:
            self.snapshot_date = pd.Timestamp(snapshot_date).replace(tzinfo=None)
        
    def fit(self, X, y=None):
        return self  # No fitting needed for aggregation
    
    def transform(self, X):
        """
        Transform raw transactions into customer-level features
        Returns: DataFrame with RFM features
        """
        print("📊 Aggregating transaction data to customer level...")
        
        # Make a copy to avoid modifying original
        X = X.copy()
        
        # Convert to datetime and REMOVE timezone if present
        X['TransactionStartTime'] = pd.to_datetime(X['TransactionStartTime']).dt.tz_localize(None)
        
        # Group by CustomerId to create customer profiles
        customer_features = X.groupby('CustomerId').agg({
            'Amount': ['count', 'sum', 'mean', 'std'],
            'TransactionStartTime': 'max',
            'FraudResult': 'sum',
            'ProductCategory': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'
        })
        
        # Flatten column names
        customer_features.columns = [
            'transaction_count', 'total_amount', 'avg_transaction', 
            'amount_std', 'last_transaction', 'fraud_count', 'most_common_category'
        ]
        
        # Calculate RFM features
        # Make sure last_transaction is timezone-naive
        customer_features['last_transaction'] = pd.to_datetime(
            customer_features['last_transaction']
        ).dt.tz_localize(None)
        
        customer_features['recency_days'] = (
            self.snapshot_date - customer_features['last_transaction']
        ).dt.days
        
        # Calculate tenure (days between first and last transaction)
        first_purchase = X.groupby('CustomerId')['TransactionStartTime'].min()
        customer_features['tenure_days'] = (
            customer_features['last_transaction'] - first_purchase
        ).dt.days
        
        # Calculate frequency (transactions per month)
        # Add small epsilon to avoid division by zero
        customer_features['frequency_per_month'] = np.where(
            customer_features['tenure_days'] > 0,
            customer_features['transaction_count'] / (customer_features['tenure_days'] / 30.0 + 1e-6),
            customer_features['transaction_count']  # If tenure is 0, use raw count
        )
        
        # In the RFMAggregator.transform() method, replace lines 75-80 with:

        # Handle infinite values properly
        mask_inf = np.isinf(customer_features['frequency_per_month'])
        if mask_inf.any():
            print(f"   Found {mask_inf.sum()} infinite values, replacing with transaction count")
            customer_features.loc[mask_inf, 'frequency_per_month'] = customer_features.loc[mask_inf, 'transaction_count']

        # Also handle NaN values in amount_std (occurs when only 1 transaction)
        customer_features['amount_std'] = customer_features['amount_std'].fillna(0)

        print(f"   Created features for {len(customer_features)} customers")
        print(f"   Features: {list(customer_features.columns)}")
        
        # Drop intermediate column
        customer_features = customer_features.drop(['last_transaction'], axis=1)
        
        # Fill NaN values in amount_std (occurs when only 1 transaction)
        customer_features['amount_std'] = customer_features['amount_std'].fillna(0)
        
        print(f"   Created features for {len(customer_features)} customers")
        print(f"   Features: {list(customer_features.columns)}")
        
        return customer_features

class FeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract additional features from transaction data"""
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        """
        Extract time-based and behavioral features
        Returns: DataFrame with extracted features
        """
        print("🔧 Extracting additional features...")
        
        X_transformed = X.copy()
        
        # 1. Time-based features (if TransactionStartTime exists)
        if 'TransactionStartTime' in X_transformed.columns:
            # Remove timezone if present
            X_transformed['TransactionStartTime'] = pd.to_datetime(
                X_transformed['TransactionStartTime']
            ).dt.tz_localize(None)
            
            # Extract time components
            X_transformed['transaction_hour'] = X_transformed['TransactionStartTime'].dt.hour
            X_transformed['transaction_day'] = X_transformed['TransactionStartTime'].dt.day
            X_transformed['transaction_month'] = X_transformed['TransactionStartTime'].dt.month
            X_transformed['transaction_year'] = X_transformed['TransactionStartTime'].dt.year
            X_transformed['transaction_dayofweek'] = X_transformed['TransactionStartTime'].dt.dayofweek
            
            # Derived time features
            X_transformed['is_weekend'] = (X_transformed['transaction_dayofweek'] >= 5).astype(int)
            X_transformed['is_business_hours'] = (
                (X_transformed['transaction_hour'] >= 9) & 
                (X_transformed['transaction_hour'] <= 17)
            ).astype(int)
        
        # 2. Transaction behavior features (from your EDA discoveries)
        if 'Amount' in X_transformed.columns:
            X_transformed['is_negative'] = (X_transformed['Amount'] < 0).astype(int)
            X_transformed['is_large'] = (X_transformed['Amount'].abs() > 10000).astype(int)
            
            # Transaction type based on amount
            X_transformed['txn_type'] = pd.cut(
                X_transformed['Amount'].abs(),
                bins=[0, 100, 1000, 10000, float('inf')],
                labels=['small', 'medium', 'large', 'very_large'],
                include_lowest=True
            )
        
        # 3. Product category features
        if 'ProductCategory' in X_transformed.columns:
            # Create indicator for financial services (your major discovery)
            X_transformed['is_financial'] = (
                X_transformed['ProductCategory'] == 'financial_services'
            ).astype(int)
        
        print(f"   Added {len([c for c in X_transformed.columns if c not in X.columns])} new features")
        return X_transformed

def create_data_pipeline():
    """
    Create the complete sklearn pipeline for data processing
    Simplified version to avoid ColumnTransformer issues
    """
    
    # Create a simpler pipeline that just aggregates and extracts
    # We'll handle preprocessing separately for now
    
    pipeline = Pipeline(steps=[
        ('aggregator', RFMAggregator()),
        ('extractor', FeatureExtractor())
    ])
    
    return pipeline

# Helper function to run the pipeline
def process_data(raw_data_path, output_path=None):
    """
    Complete function to process raw data through the pipeline
    Simplified version
    """
    print("=" * 60)
    print("DATA PROCESSING PIPELINE")
    print("=" * 60)
    
    # Load data
    print(f"📂 Loading data from {raw_data_path}")
    df = pd.read_csv(raw_data_path)
    print(f"   Loaded {len(df):,} transactions")
    
    # Create and run pipeline
    pipeline = create_data_pipeline()
    processed_features = pipeline.fit_transform(df)
    
    print(f"✅ Processing complete!")
    print(f"   Original shape: {df.shape}")
    print(f"   Processed shape: {processed_features.shape}")
    
    # Save if output path provided
    if output_path:
        processed_features.to_csv(output_path)
        print(f"💾 Saved processed features to {output_path}")
    
    return processed_features, pipeline