import json
import os
import numpy as np
import xgboost as xgb
from xgboost import Booster
import joblib

def model_fn(model_dir):
    """Load model and scaler from model_dir."""
    model_path = os.path.join(model_dir, 'xgboost-model')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    model = Booster(model_file=model_path)
    scaler = joblib.load(scaler_path)
    return {'model': model, 'scaler': scaler}

def input_fn(input_data, content_type):
    """Parse input data."""
    if content_type == 'application/json':
        data = json.loads(input_data)
        instances = np.array(data['instances'])
        # Ensure 2D array
        if len(instances.shape) == 1:
            instances = instances.reshape(1, -1)
        return instances
    elif content_type == 'text/csv':
        # Parse CSV string
        import io
        if isinstance(input_data, bytes):
            input_data = input_data.decode('utf-8')
        data = np.loadtxt(io.StringIO(input_data), delimiter=',')
        # Ensure 2D array
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        return data
    else:
        # Try to parse as CSV by default
        import io
        if isinstance(input_data, bytes):
            input_data = input_data.decode('utf-8')
        data = np.loadtxt(io.StringIO(input_data), delimiter=',')
        # Ensure 2D array
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        return data

def predict_fn(input_data, model_dict):
    """Predict with scaling."""
    scaler = model_dict['scaler']
    model = model_dict['model']
    
    # Ensure input is 2D array
    if len(input_data.shape) == 1:
        input_data = input_data.reshape(1, -1)
    
    # Scale the input data (same scaler used in training)
    X_scaled = scaler.transform(input_data)
    
    # Convert to DMatrix for XGBoost Booster
    dmatrix = xgb.DMatrix(X_scaled)
    
    # Predict: returns probability of class 1 (fraud) for binary:logistic
    # Value range: 0.0 to 1.0
    # < 0.5 = Normal (0), >= 0.5 = Fraud (1)
    probs = model.predict(dmatrix)
    
    return probs

def output_fn(prediction, content_type):
    """Output prediction."""
    # prediction is numpy array from predict_fn
    if isinstance(prediction, np.ndarray):
        prediction = prediction.tolist()
    
    if content_type == 'application/json':
        return json.dumps({'probabilities': prediction})
    else:
        # Return as JSON string for easier parsing
        return json.dumps({'probabilities': prediction})