# run_feature_engineering.py
import pandas as pd
import os
import sys
from datetime import datetime

# Add src to Python path
sys.path.append('src')

def main():
    """Main function to run feature engineering on full dataset"""
    
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    
    # 1. Check if data exists
    data_path = "data/raw/data.csv"
    if not os.path.exists(data_path):
        print(f"❌ Data not found at {data_path}")
        print("Please ensure data.csv is in data/raw/")
        return
    
    print(f"📂 Data found: {data_path}")
    
    # 2. Load data
    print("\n📥 Loading data...")
    start_time = datetime.now()
    
    try:
        df = pd.read_csv(data_path)
        print(f"   Loaded {len(df):,} transactions")
        print(f"   Columns: {list(df.columns)}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # 3. Import and run feature engineering
    print("\n🔧 Creating customer features...")
    
    try:
        from feature_engineering import create_customer_features
        
        # Create features with current date as snapshot
        features = create_customer_features(df)
        
    except Exception as e:
        print(f"❌ Error in feature engineering: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 4. Save results
    print("\n💾 Saving results...")
    
    # Create output directory if it doesn't exist
    os.makedirs("data/processed", exist_ok=True)
    
    output_path = "data/processed/customer_features.csv"
    features.to_csv(output_path)
    
    # Also save a sample for quick viewing
    sample_path = "data/processed/customer_features_sample.csv"
    features.head(100).to_csv(sample_path)  # First 100 customers
    
    # 5. Generate report
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)
    
    elapsed = datetime.now() - start_time
    
    print(f"\n📊 RESULTS SUMMARY:")
    print(f"   Input: {len(df):,} transactions")
    print(f"   Output: {len(features):,} customers")
    print(f"   Features created: {len(features.columns)}")
    print(f"   Time elapsed: {elapsed.total_seconds():.1f} seconds")
    
    print(f"\n💾 Output files:")
    print(f"   Full features: {output_path}")
    print(f"   Sample (100 customers): {sample_path}")
    
    print(f"\n📈 KEY STATISTICS:")
    print(f"   Avg transactions/customer: {features['transaction_count'].mean():.1f}")
    print(f"   Avg total amount: ${features['total_amount'].mean():,.2f}")
    print(f"   Avg recency: {features['recency_days'].mean():.1f} days")
    print(f"   Customers with fraud: {features['fraud_count'].sum():,}")
    print(f"   % with negative transactions: {(features['negative_count'] > 0).sum() / len(features) * 100:.1f}%")
    
    print(f"\n✅ Task 3 Complete: Feature Engineering Done!")
    print(f"   Next: Task 4 - Create proxy target variable")

if __name__ == "__main__":
    main()