# run_data_processing.py
import sys
import os
import pandas as pd

# Add src to path
sys.path.append('src')

from data_processing import process_data

# Update the main() function in run_data_processing.py
def main():
    """Main function to run the data processing pipeline"""
    
    print("=" * 60)
    print("CREDIT RISK DATA PROCESSING - TASK 3 (FIXED VERSION)")
    print("=" * 60)
    
    # Define paths
    raw_data_path = "data/raw/data.csv"
    output_path = "data/processed/model_features.csv"
    
    # Check if data exists
    if not os.path.exists(raw_data_path):
        print(f"❌ ERROR: Data not found at {raw_data_path}")
        print("Please ensure data.csv is in data/raw/")
        return
    
    print(f"📂 Found data at {raw_data_path}")
    
    # Load a small sample first to check data
    print("\n🔍 Checking data sample...")
    try:
        sample = pd.read_csv(raw_data_path, nrows=5)
        print(f"Sample loaded. Columns: {list(sample.columns)}")
        if 'TransactionStartTime' in sample.columns:
            print(f"TransactionStartTime sample: {sample['TransactionStartTime'].head().tolist()}")
    except Exception as e:
        print(f"❌ Error loading sample: {e}")
        return
    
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
        
        print(f"\n🔍 First 5 feature names:")
        for i, col in enumerate(features.columns[:5]):
            print(f"   {i+1}. {col}")
        
        print(f"\n💾 Features saved to: {output_path}")
        
        # Save the pipeline
        import joblib
        pipeline_path = "models/data_pipeline.joblib"
        joblib.dump(pipeline, pipeline_path)
        print(f"   Pipeline saved to: {pipeline_path}")
        
        print("\n✅ TASK 3 COMPLETE!")
        
    except Exception as e:
        print(f"\n❌ ERROR during processing: {e}")
        print("\nDebug info:")
        print(f"Error type: {type(e).__name__}")
        
        # Try to provide more specific help
        if "tz-naive" in str(e) or "tz-aware" in str(e):
            print("\n💡 TIMEZONE FIX NEEDED:")
            print("Your data has timezone info. Let's check the actual format...")
            print("Try running: python -c \"import pandas as pd; df=pd.read_csv('data/raw/data.csv', nrows=1); print(df['TransactionStartTime'].iloc[0])\"")
        
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()