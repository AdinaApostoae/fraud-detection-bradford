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
    X_scaled = scaler.transform(input_data)
    # Convert to DMatrix for XGBoost Booster
    dmatrix = xgb.DMatrix(X_scaled)
    probs = model.predict(dmatrix)
    return probs

def output_fn(prediction, content_type):
    """Output prediction."""
    if content_type == 'application/json':
        return json.dumps({'probabilities': prediction.tolist()})
    else:
        return str(prediction)