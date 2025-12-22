#!/bin/bash
echo "Installing dependencies..."
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib
pip install fastapi uvicorn pydantic
pip install mlflow xgboost
echo "✅ Dependencies installed!"
