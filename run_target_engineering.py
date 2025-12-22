# Create run_target_engineering.py in project root
import sys
import os

sys.path.append('src')

from target_engineering import create_and_save_target

def main():
    """Main function to create proxy target variable"""
    
    print("=" * 60)
    print("TASK 4: PROXY TARGET VARIABLE ENGINEERING")
    print("=" * 60)
    
    # Define paths
    features_path = "data/processed/model_features.csv"
    output_path = "data/processed/features_with_target.csv"
    
    # Check if features exist
    if not os.path.exists(features_path):
        print(f"❌ ERROR: Features not found at {features_path}")
        print("Please run Task 3 first to create features")
        print("\nTo run Task 3: python run_data_processing.py")
        return
    
    print(f"📂 Found features at {features_path}")
    
    # Run target engineering
    try:
        features_with_target, creator = create_and_save_target(
            features_path, 
            output_path
        )
        
        # Summary
        print("\n" + "=" * 60)
        print("TASK 4 COMPLETE - SUMMARY")
        print("=" * 60)
        
        high_risk_count = features_with_target['is_high_risk'].sum()
        high_risk_percent = (high_risk_count / len(features_with_target)) * 100
        
        print(f"\n📊 Target Variable Distribution:")
        print(f"   Total customers: {len(features_with_target)}")
        print(f"   High-risk customers: {high_risk_count} ({high_risk_percent:.1f}%)")
        print(f"   Low/Medium-risk customers: {len(features_with_target) - high_risk_count} ({100 - high_risk_percent:.1f}%)")
        
        print(f"\n💾 Output saved to: {output_path}")
        print(f"📊 Visualizations saved to: reports/cluster_analysis.png")
        
        print("\n✅ READY FOR TASK 5: Model Training")
        print("   You now have features AND target variable for model training!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()