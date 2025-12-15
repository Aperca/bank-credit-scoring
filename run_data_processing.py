# run_data_processing.py
import sys
import os
import pandas as pd

# Add src to path
sys.path.append('src')

from data_processing import process_data

def main():
    """Run the data processing pipeline on actual data"""
    
    print("=" * 60)
    print("CREDIT RISK DATA PROCESSING - TASK 3")
    print("=" * 60)
    
    # Define paths
    raw_data_path = "data/raw/data.csv"
    output_path = "data/processed/model_features.csv"
    
    # Check if data exists
    if not os.path.exists(raw_data_path):
        print(f"❌ ERROR: Data not found at {raw_data_path}")
        print("Please ensure data.csv is in data/raw/")
        print("\nCurrent directory contents:")
        print(os.listdir('.'))
        if os.path.exists('data'):
            print("\ndata/ directory contents:")
            print(os.listdir('data'))
            if os.path.exists('data/raw'):
                print("\ndata/raw/ directory contents:")
                print(os.listdir('data/raw'))
        return
    
    print(f"📂 Found data at {raw_data_path}")
    
    # Run the pipeline
    try:
        print("\n🚀 Starting data processing pipeline...")
        features, pipeline = process_data(raw_data_path, output_path)
        
        # Display results
        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE - SUMMARY")
        print("=" * 60)
        
        print(f"\n📊 Data Shape: {features.shape}")
        print(f"   Rows (customers): {features.shape[0]}")
        print(f"   Columns (features): {features.shape[1]}")
        
        print(f"\n🔍 First 5 features:")
        for i, col in enumerate(features.columns[:5]):
            print(f"   {i+1}. {col}")
        
        print(f"\n💰 Feature statistics:")
        # Check a few key features
        if 'num__transaction_count' in features.columns:
            print(f"   Avg transactions per customer: {features['num__transaction_count'].mean():.1f}")
        
        if 'num__total_amount' in features.columns:
            print(f"   Avg total amount: ${features['num__total_amount'].mean():,.2f}")
        
        if 'cat__is_negative_1' in features.columns:
            # This is the one-hot encoded version of is_negative=1
            neg_customers = features['cat__is_negative_1'].sum()
            print(f"   Customers with negative transactions: {neg_customers} ({neg_customers/len(features)*100:.1f}%)")
        
        print(f"\n💾 Features saved to: {output_path}")
        
        # Save the pipeline for later use (Task 5)
        import joblib
        pipeline_path = "models/data_pipeline.joblib"
        joblib.dump(pipeline, pipeline_path)
        print(f"   Pipeline saved to: {pipeline_path}")
        
        print("\n✅ TASK 3 COMPLETE: Feature engineering pipeline built and tested!")
        print("   Next: Task 4 - Create proxy target variable")
        
    except Exception as e:
        print(f"\n❌ ERROR during processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()