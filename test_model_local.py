"""
Test model locally to verify it works correctly before deploying to SageMaker.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import joblib

# Load data
print("Loading data...")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Prepare features (32 features, excluding Class)
feature_names = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", 
    "Amount", "Log_Amount", "Hour"
]

X_train = train_df[feature_names].values
y_train = train_df['Class'].values

# Filter out rows with NaN in Class column for test set
test_df_clean = test_df.dropna(subset=['Class'])
X_test = test_df_clean[feature_names].values
y_test = test_df_clean['Class'].values

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Class distribution - Train: {np.bincount(y_train.astype(int))}")
print(f"Class distribution - Test: {np.bincount(y_test.astype(int))}")
print(f"Note: Filtered out {len(test_df) - len(test_df_clean)} rows with NaN Class")

# Scale
print("\nScaling data...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model (same as SageMaker)
print("\nTraining model...")
model = XGBClassifier(n_estimators=100, objective='binary:logistic', random_state=42)
model.fit(X_train_scaled, y_train)

# Predict
print("\nPredicting on test set...")
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]  # Probability of class 1 (fraud)
y_pred = (y_pred_proba > 0.5).astype(int)

# Evaluate
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Test on sample
print("\n" + "="*50)
print("Testing on first 10 samples from test.csv:")
print("="*50)

# Use clean test_df for sample
sample_df = test_df_clean.head(10)
X_sample = sample_df[feature_names].values
y_sample = sample_df['Class'].values
X_sample_scaled = scaler.transform(X_sample)

probs = model.predict_proba(X_sample_scaled)[:, 1]
preds = (probs > 0.5).astype(int)

results = pd.DataFrame({
    'Actual_Class': y_sample,
    'Predicted_Probability': probs,
    'Predicted_Class': preds,
    'Correct': (y_sample == preds)
})

print(results.to_string(index=False))
print(f"\nCorrect: {results['Correct'].sum()}/10")

# Test with different thresholds
print("\n" + "="*50)
print("Testing different thresholds:")
print("="*50)

for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
    preds_thresh = (probs > threshold).astype(int)
    correct = (y_sample == preds_thresh).sum()
    print(f"Threshold {threshold:.1f}: {correct}/10 correct")

