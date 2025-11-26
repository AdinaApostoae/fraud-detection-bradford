import argparse
import os
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve, auc
from xgboost import XGBClassifier
import joblib

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_round', type=int, default=100)
    args, _ = parser.parse_known_args()

    # Load train data (SageMaker mount /opt/ml/input/data/train)
    train = pd.read_csv('/opt/ml/input/data/train/train.csv')
    X_train = train.drop('Class', axis=1)
    y_train = train['Class']

    # Scale features (match local prep)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train model
    model = XGBClassifier(n_estimators=args.num_round, objective='binary:logistic')
    model.fit(X_train_scaled, y_train)

    # Load validation if provided and compute AUPRC
    if os.path.exists('/opt/ml/input/data/validation/validation.csv'):
        validation = pd.read_csv('/opt/ml/input/data/validation/validation.csv')
        X_val = validation.drop('Class', axis=1)
        y_val = validation['Class']
        X_val_scaled = scaler.transform(X_val)
        y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
        precision, recall, _ = precision_recall_curve(y_val, y_pred_proba)
        auprc = auc(recall, precision)
        print(f"AUPRC on validation: {auprc:.4f}")

    # Save native XGBoost format for inference container
    model.save_model(os.path.join('/opt/ml/model', 'xgboost-model'))
    joblib.dump(scaler, os.path.join('/opt/ml/model', 'scaler.pkl'))  # For inference scaling

    print("Training complete. Model saved as 'xgboost-model'.")