import argparse
import os
import csv
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc
from xgboost import XGBClassifier
import joblib

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_round', type=int, default=100)
    args, _ = parser.parse_known_args()

    # Load train using numpy (avoid pandas version conflicts)
    try:
        train_path = '/opt/ml/input/data/train/train.csv'
        print(f"Loading training data from {train_path}")
        data = np.loadtxt(train_path, delimiter=',', skiprows=1)  # Skip header
        print(f"Loaded {len(data)} rows")
        # Last column is Class (target), rest are features
        X_train = data[:, :-1]
        y_train = data[:, -1].astype(int)
        print(f"Features: {X_train.shape[1]}, Samples: {X_train.shape[0]}")
    except Exception as e:
        print(f"Error loading training data: {e}")
        raise

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train with class weights to handle imbalance
    # Calculate class weights (inverse frequency)
    from collections import Counter
    class_counts = Counter(y_train)
    total = len(y_train)
    weight_for_0 = total / (2.0 * class_counts[0])
    weight_for_1 = total / (2.0 * class_counts[1])
    class_weights = {0: weight_for_0, 1: weight_for_1}
    
    print(f"Class weights: {class_weights}")
    
    model = XGBClassifier(
        n_estimators=args.num_round, 
        objective='binary:logistic',
        scale_pos_weight=class_weights[1] / class_weights[0],  # Weight for positive class
        max_depth=6,  # Deeper trees for better pattern learning
        learning_rate=0.1,  # Lower learning rate for better convergence
        subsample=0.8,  # Prevent overfitting
        colsample_bytree=0.8  # Feature sampling
    )
    model.fit(X_train_scaled, y_train)

    # Validation if available
    validation_path = '/opt/ml/input/data/validation/test.csv'
    try:
        if os.path.exists(validation_path):
            val_data = np.loadtxt(validation_path, delimiter=',', skiprows=1)
            X_val = val_data[:, :-1]
            y_val = val_data[:, -1].astype(int)
            X_val_scaled = scaler.transform(X_val)
            y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
            precision, recall, _ = precision_recall_curve(y_val, y_pred_proba)
            auprc = auc(recall, precision)
            print(f"AUPRC on validation: {auprc:.4f}")
        else:
            print("Validation file not found, skipping validation.")
    except Exception as e:
        print(f"Warning: Could not run validation: {e}")

    # Save native for inference (XGBoost format)
    try:
        model_path = os.path.join('/opt/ml/model', 'xgboost-model')
        model.get_booster().save_model(model_path)
        print(f"Model saved to {model_path}")
        
        scaler_path = os.path.join('/opt/ml/model', 'scaler.pkl')
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
        
        print("Training complete.")
    except Exception as e:
        print(f"Error saving model: {e}")
        raise