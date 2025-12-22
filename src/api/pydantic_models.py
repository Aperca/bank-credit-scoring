from pydantic import BaseModel, Field
from typing import List, Optional
import numpy as np

class PredictionRequest(BaseModel):
    """Request model for predictions"""
    features: List[float] = Field(..., description="List of feature values")
    
    class Config:
        schema_extra = {
            "example": {
                "features": [25, 1500.0, 60.0, 50.0, 0, 0, 45.0, 180.0, 2.5, 0, 0.2, 0]
            }
        }

class PredictionResponse(BaseModel):
    """Response model for predictions"""
    prediction: int = Field(..., description="0 = low risk, 1 = high risk")
    probability: float = Field(..., description="Risk probability (0 to 1)")
    risk_level: str = Field(..., description="Risk category")
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": 0,
                "probability": 0.23,
                "risk_level": "low"
            }
        }