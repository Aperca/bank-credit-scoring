from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.pydantic_models import PredictionRequest, PredictionResponse

# Initialize FastAPI app
app = FastAPI(
    title="Credit Risk Prediction API",
    description="API for predicting credit risk using machine learning",
    version="1.0.0"
)

# Global variables for model and features
model = None
feature_names = None

@app.on_event("startup")
def load_model():
    """Load the trained model on startup"""
    global model, feature_names
    
    try:
        # Try to load the latest model
        model_path = "models/best_model_latest.joblib"
        if not os.path.exists(model_path):
            # Try to find any model
            model_files = [f for f in os.listdir("models") if f.endswith(".joblib")]
            if model_files:
                model_path = f"models/{model_files[0]}"
            else:
                raise FileNotFoundError("No model found in models/ directory")
        
        model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
        
        # Get feature names (this is a hack - in real scenario, save them during training)
        # For now, create dummy feature names
        if hasattr(model, 'feature_names_in_'):
            feature_names = list(model.feature_names_in_)
        else:
            # Create placeholder names
            feature_names = [f"feature_{i}" for i in range(12)]  # Adjust based on your features
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise

@app.get("/")
def read_root():
    """Root endpoint - API information"""
    return {
        "message": "Credit Risk Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "GET /": "API information",
            "GET /health": "Health check",
            "POST /predict": "Make prediction"
        }
    }

@app.get("/health")
def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model else None
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Make a credit risk prediction"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert features to numpy array
        features_array = np.array(request.features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        probability = model.predict_proba(features_array)[0][1]
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "low"
        elif probability < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/model-info")
def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_type": type(model).__name__,
        "n_features": model.n_features_in_ if hasattr(model, 'n_features_in_') else "unknown",
        "feature_names": feature_names,
        "parameters": model.get_params() if hasattr(model, 'get_params') else {}
    }
    
    return info