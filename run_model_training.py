# Create run_model_training.py in project root
import sys
import os

sys.path.append('src')

def main():
    """Main function to run model training pipeline"""
    
    print("=" * 60)
    print("TASK 5: MODEL TRAINING AND TRACKING")
    print("=" * 60)
    
    # Define paths
    features_path = "data/processed/features_with_target.csv"
    
    # Check if features exist
    if not os.path.exists(features_path):
        print(f"❌ ERROR: Features with target not found at {features_path}")
        print("Please run Task 4 first to create target variable")
        print("\nTo run Task 4: python run_target_engineering.py")
        return
    
    print(f"📂 Found features at {features_path}")
    
    # Check MLflow setup
    try:
        import mlflow
        print(f"✅ MLflow is available")
    except ImportError:
        print(f"❌ MLflow not installed. Run: pip install mlflow")
        return
    
    # Run training
    try:
        from train import run_training_pipeline
        
        print("\n🚀 Starting model training pipeline...")
        print("   This will train 3 models and compare them")
        print("   All experiments will be logged to MLflow")
        
        trainer, results, comparison = run_training_pipeline(features_path)
        
        # Instructions for viewing results
        print(f"\n{'='*60}")
        print("HOW TO VIEW YOUR RESULTS:")
        print(f"{'='*60}")
        print("1. Open a new terminal")
        print("2. Run: mlflow ui")
        print("3. Open browser to: http://localhost:5000")
        print("4. View all experiments, metrics, and models")
        print(f"\n📊 Best model saved to: models/best_model_*.joblib")
        print(f"📈 Comparison saved to: reports/model_comparison.csv")
        
    except Exception as e:
        print(f"\n❌ ERROR during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()