# src/train.py
"""
Model Training for Credit Risk Prediction

Trains and compares multiple models:
1. Logistic Regression (interpretable)
2. Random Forest (balanced)
3. XGBoost (high performance)

Uses MLflow for experiment tracking
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
import mlflow
import mlflow.sklearn
import xgboost as xgb
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class CreditRiskModelTrainer:
    """
    Handles end-to-end model training, evaluation, and tracking
    """
    
    def __init__(self, experiment_name="credit_risk_modeling", random_state=42):
        """
        Initialize the model trainer
        
        Parameters:
        -----------
        experiment_name : str
            Name for MLflow experiment
        random_state : int
            For reproducible results
        """
        self.random_state = random_state
        self.experiment_name = experiment_name
        self.best_model = None
        self.best_model_name = None
        
        # Setup MLflow
        mlflow.set_experiment(experiment_name)
        print(f"📊 MLflow experiment: {experiment_name}")
    
    def load_and_prepare_data(self, features_path, test_size=0.2):
        """
        Load features with target and prepare for modeling
        
        Parameters:
        -----------
        features_path : str
            Path to features_with_target.csv
        test_size : float
            Proportion of data for testing (0.2 = 20%)
            
        Returns:
        --------
        X_train, X_test, y_train, y_test : split data
        """
        print("=" * 60)
        print("DATA PREPARATION FOR MODELING")
        print("=" * 60)
        
        # Load data
        print(f"📂 Loading data from {features_path}")
        data = pd.read_csv(features_path, index_col=0)
        
        # Check required column
        if 'is_high_risk' not in data.columns:
            raise ValueError("Target column 'is_high_risk' not found in data")
        
        # Separate features and target
        X = data.drop('is_high_risk', axis=1)
        y = data['is_high_risk']
        
        print(f"   Loaded {len(data)} samples")
        print(f"   Features: {X.shape[1]}")
        print(f"   Target distribution: {y.value_counts().to_dict()}")
        
        # Split into train and test sets
        print(f"\n🔀 Splitting data (test_size={test_size})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=y  # Keep same class distribution in both sets
        )
        
        print(f"   Training set: {X_train.shape[0]} samples")
        print(f"   Test set: {X_test.shape[0]} samples")
        print(f"   Features: {X_train.shape[1]}")
        
        # Store for later use
        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, run_name="logistic_regression"):
        """
        Train and evaluate Logistic Regression model
        
        Why Logistic Regression?
        - Highly interpretable (Basel II requirement)
        - Good baseline model
        - Fast to train
        """
        print(f"\n{'='*60}")
        print(f"TRAINING: Logistic Regression")
        print(f"{'='*60}")
        
        with mlflow.start_run(run_name=run_name):
            # Start MLflow tracking for this run
            
            # 1. Define the model
            model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,  # Increase for convergence
                class_weight='balanced'  # Handle imbalanced classes
            )
            
            # 2. Define hyperparameters to tune
            param_grid = {
                'C': [0.01, 0.1, 1, 10],  # Regularization strength
                'penalty': ['l2'],  # Regularization type
                'solver': ['lbfgs', 'liblinear']  # Optimization algorithm
            }
            
            # 3. Perform grid search with cross-validation
            print("   Tuning hyperparameters with GridSearchCV...")
            grid_search = GridSearchCV(
                model, 
                param_grid, 
                cv=5,  # 5-fold cross-validation
                scoring='roc_auc',  # Optimize for ROC-AUC
                n_jobs=-1,  # Use all CPU cores
                verbose=0  # No output during training
            )
            
            # 4. Train the model
            print("   Training model...")
            grid_search.fit(self.X_train, self.y_train)
            
            # 5. Get the best model
            best_model = grid_search.best_estimator_
            
            # 6. Make predictions
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
            
            # 7. Calculate evaluation metrics
            metrics = self._calculate_metrics(self.y_test, y_pred, y_pred_proba)
            
            # 8. Log everything to MLflow
            self._log_mlflow_run(
                model=best_model,
                model_name="LogisticRegression",
                params=grid_search.best_params_,
                metrics=metrics
            )
            
            # 9. Print results
            print(f"\n✅ Training complete!")
            print(f"   Best parameters: {grid_search.best_params_}")
            print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
            print(f"   F1-Score: {metrics['f1']:.4f}")
            
            return best_model, metrics
    
    def train_random_forest(self, run_name="random_forest"):
        """
        Train and evaluate Random Forest model
        
        Why Random Forest?
        - Handles non-linear relationships
        - Less prone to overfitting
        - Provides feature importance
        """
        print(f"\n{'='*60}")
        print(f"TRAINING: Random Forest")
        print(f"{'='*60}")
        
        with mlflow.start_run(run_name=run_name):
            # 1. Define the model
            model = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
            
            # 2. Define hyperparameters to tune
            param_grid = {
                'n_estimators': [100, 200],  # Number of trees
                'max_depth': [10, 20, None],  # Tree depth
                'min_samples_split': [2, 5],  # Minimum samples to split
                'min_samples_leaf': [1, 2]  # Minimum samples per leaf
            }
            
            # 3. Perform grid search
            print("   Tuning hyperparameters...")
            grid_search = GridSearchCV(
                model, param_grid, 
                cv=3,  # 3-fold CV (RF is slower to train)
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
            
            # 4. Train the model
            print("   Training model...")
            grid_search.fit(self.X_train, self.y_train)
            
            # 5. Get best model
            best_model = grid_search.best_estimator_
            
            # 6. Make predictions
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
            
            # 7. Calculate metrics
            metrics = self._calculate_metrics(self.y_test, y_pred, y_pred_proba)
            
            # 8. Get feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # 9. Log to MLflow
            self._log_mlflow_run(
                model=best_model,
                model_name="RandomForest",
                params=grid_search.best_params_,
                metrics=metrics,
                feature_importance=feature_importance
            )
            
            # 10. Print results
            print(f"\n✅ Training complete!")
            print(f"   Best parameters: {grid_search.best_params_}")
            print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
            
            # Show top 5 features
            print(f"\n🔝 Top 5 important features:")
            for i, row in feature_importance.head(5).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
            
            return best_model, metrics
    
    def train_xgboost(self, run_name="xgboost"):
        """
        Train and evaluate XGBoost model
        
        Why XGBoost?
        - State-of-the-art for tabular data
        - Handles missing values
        - Often best performance
        """
        print(f"\n{'='*60}")
        print(f"TRAINING: XGBoost")
        print(f"{'='*60}")
        
        with mlflow.start_run(run_name=run_name):
            # 1. Define the model
            model = xgb.XGBClassifier(
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='logloss',
                n_jobs=-1
            )
            
            # 2. Define hyperparameters to tune
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 6],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            }
            
            # 3. Perform grid search
            print("   Tuning hyperparameters...")
            grid_search = GridSearchCV(
                model, param_grid,
                cv=3,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=0
            )
            
            # 4. Train the model
            print("   Training model...")
            grid_search.fit(self.X_train, self.y_train)
            
            # 5. Get best model
            best_model = grid_search.best_estimator_
            
            # 6. Make predictions
            y_pred = best_model.predict(self.X_test)
            y_pred_proba = best_model.predict_proba(self.X_test)[:, 1]
            
            # 7. Calculate metrics
            metrics = self._calculate_metrics(self.y_test, y_pred, y_pred_proba)
            
            # 8. Get feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            # 9. Log to MLflow
            self._log_mlflow_run(
                model=best_model,
                model_name="XGBoost",
                params=grid_search.best_params_,
                metrics=metrics,
                feature_importance=feature_importance
            )
            
            # 10. Print results
            print(f"\n✅ Training complete!")
            print(f"   Best parameters: {grid_search.best_params_}")
            print(f"   ROC-AUC: {metrics['roc_auc']:.4f}")
            
            # Show top 5 features
            print(f"\n🔝 Top 5 important features:")
            for i, row in feature_importance.head(5).iterrows():
                print(f"   {row['feature']}: {row['importance']:.4f}")
            
            return best_model, metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """
        Calculate all evaluation metrics
        
        Why these metrics for credit risk?
        - ROC-AUC: Overall performance (most important)
        - F1-Score: Balance of precision and recall
        - Precision: How many predicted high-risk are actually high-risk
        - Recall: How many actual high-risk did we catch
        - Accuracy: Overall correctness
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        return metrics
    
    def _log_mlflow_run(self, model, model_name, params, metrics, feature_importance=None):
        """
        Log everything to MLflow for experiment tracking
        
        Why MLflow?
        - Track all experiments
        - Compare models
        - Reproducibility
        - Model versioning
        """
        # 1. Log parameters
        mlflow.log_params(params)
        
        # 2. Log metrics
        mlflow.log_metrics(metrics)
        
        # 3. Log model
        mlflow.sklearn.log_model(model, "model")
        
        # 4. Log feature importance if available
        if feature_importance is not None:
            # Save to CSV and log as artifact
            importance_path = f"feature_importance_{model_name}.csv"
            feature_importance.to_csv(importance_path, index=False)
            mlflow.log_artifact(importance_path)
        
        # 5. Log classification report
        report = classification_report(self.y_test, model.predict(self.X_test))
        report_path = f"classification_report_{model_name}.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        mlflow.log_artifact(report_path)
        
        # 6. Log confusion matrix plot
        fig, ax = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, model.predict(self.X_test))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax)
        cm_path = f"confusion_matrix_{model_name}.png"
        plt.savefig(cm_path, bbox_inches='tight', dpi=150)
        plt.close()
        mlflow.log_artifact(cm_path)
    
    def compare_models(self, results):
        """
        Compare all trained models and select the best one
        """
        print(f"\n{'='*60}")
        print(f"MODEL COMPARISON")
        print(f"{'='*60}")
        
        # Create comparison table
        comparison = []
        for model_name, (model, metrics) in results.items():
            comparison.append({
                'Model': model_name,
                'ROC-AUC': metrics['roc_auc'],
                'F1-Score': metrics['f1'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall']
            })
        
        comparison_df = pd.DataFrame(comparison)
        comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
        
        print("\n📊 MODEL PERFORMANCE COMPARISON:")
        print(comparison_df.to_string(index=False))
        
        # Select best model based on ROC-AUC
        self.best_model_name = comparison_df.iloc[0]['Model']
        best_roc_auc = comparison_df.iloc[0]['ROC-AUC']
        
        print(f"\n🏆 BEST MODEL: {self.best_model_name}")
        print(f"   ROC-AUC: {best_roc_auc:.4f}")
        
        # Get the actual best model
        self.best_model = results[self.best_model_name][0]
        
        # Save the best model
        self._save_best_model()
        
        return comparison_df
    
    def _save_best_model(self):
        """Save the best model for deployment"""
        print(f"\n💾 Saving best model...")
        
        # Create models directory if it doesn't exist
        import os
        os.makedirs('models', exist_ok=True)
        
        # Save model
        model_path = f"models/best_model_{self.best_model_name}.joblib"
        joblib.dump(self.best_model, model_path)
        
        # Also save as latest
        latest_path = "models/best_model_latest.joblib"
        joblib.dump(self.best_model, latest_path)
        
        print(f"   Model saved to: {model_path}")
        print(f"   Also saved as: {latest_path}")
    
    def run_complete_training(self, features_path):
        """
        Run complete training pipeline
        
        Steps:
        1. Load and prepare data
        2. Train 3 models
        3. Compare models
        4. Save best model
        """
        print("=" * 60)
        print("CREDIT RISK MODEL TRAINING - TASK 5")
        print("=" * 60)
        
        # 1. Load and prepare data
        self.load_and_prepare_data(features_path)
        
        # 2. Train all models
        print(f"\n🚀 Starting model training...")
        print(f"   Will train: Logistic Regression, Random Forest, XGBoost")
        
        results = {}
        
        # Train Logistic Regression
        print(f"\n{'='*40}")
        print("1. Logistic Regression")
        lr_model, lr_metrics = self.train_logistic_regression()
        results['LogisticRegression'] = (lr_model, lr_metrics)
        
        # Train Random Forest
        print(f"\n{'='*40}")
        print("2. Random Forest")
        rf_model, rf_metrics = self.train_random_forest()
        results['RandomForest'] = (rf_model, rf_metrics)
        
        # Train XGBoost
        print(f"\n{'='*40}")
        print("3. XGBoost")
        xgb_model, xgb_metrics = self.train_xgboost()
        results['XGBoost'] = (xgb_model, xgb_metrics)
        
        # 3. Compare models
        print(f"\n{'='*60}")
        print("FINAL MODEL EVALUATION")
        print(f"{'='*60}")
        
        comparison_df = self.compare_models(results)
        
        # 4. Save comparison results
        os.makedirs('reports', exist_ok=True)
        comparison_path = "reports/model_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        
        print(f"\n💾 Comparison saved to: {comparison_path}")
        print(f"\n✅ TASK 5 COMPLETE!")
        print(f"   Best model: {self.best_model_name}")
        print(f"   View results: mlflow ui")
        
        return results, comparison_df

# Helper function for easy usage
def run_training_pipeline(features_path):
    """
    Complete function to run the training pipeline
    """
    trainer = CreditRiskModelTrainer(
        experiment_name="credit_risk_week4",
        random_state=42
    )
    
    results, comparison = trainer.run_complete_training(features_path)
    
    return trainer, results, comparison

if __name__ == "__main__":
    # For direct execution
    features_path = "data/processed/features_with_target.csv"
    run_training_pipeline(features_path)