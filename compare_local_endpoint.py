"""
Compare local model predictions vs SageMaker endpoint predictions
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import json

# Load data
print("Loading test data...")
test_df = pd.read_csv('test.csv').dropna(subset=['Class'])
feature_names = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", 
    "Amount", "Log_Amount", "Hour"
]

X_test = test_df[feature_names].values
y_test = test_df['Class'].values

# Train local model (same as SageMaker)
print("Training local model...")
train_df = pd.read_csv('train.csv')
X_train = train_df[feature_names].values
y_train = train_df['Class'].values

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Calculate class weights (same as SageMaker training)
from collections import Counter
class_counts = Counter(y_train)
total = len(y_train)
weight_for_0 = total / (2.0 * class_counts[0])
weight_for_1 = total / (2.0 * class_counts[1])
scale_pos_weight = weight_for_1 / weight_for_0

print(f"Class distribution: {class_counts}")
print(f"Scale pos weight: {scale_pos_weight:.4f}")

model = XGBClassifier(
    n_estimators=100, 
    objective='binary:logistic', 
    random_state=42,
    scale_pos_weight=scale_pos_weight  # Match SageMaker model
)
model.fit(X_train_scaled, y_train)

# Predict local
print("Predicting locally...")
local_probs = model.predict_proba(X_test_scaled)[:, 1]
local_preds = (local_probs > 0.5).astype(int)

# Test on sample (first 10 rows with Class)
sample_df = test_df.head(10)
X_sample = sample_df[feature_names].values
y_sample = sample_df['Class'].values
X_sample_scaled = scaler.transform(X_sample)

local_sample_probs = model.predict_proba(X_sample_scaled)[:, 1]
local_sample_preds = (local_sample_probs > 0.5).astype(int)

print("\n" + "="*60)
print("LOCAL MODEL PREDICTIONS (First 10 samples):")
print("="*60)
results_local = pd.DataFrame({
    'Actual_Class': y_sample,
    'Local_Probability': local_sample_probs,
    'Local_Predicted': local_sample_preds,
    'Correct': (y_sample == local_sample_preds)
})
print(results_local.to_string(index=False))
print(f"\nLocal Accuracy (10 samples): {results_local['Correct'].sum()}/10")

# Show what should be sent to endpoint
print("\n" + "="*60)
print("SAMPLE DATA TO SEND TO ENDPOINT:")
print("="*60)
for i, (idx, row) in enumerate(sample_df.iterrows()):
    csv_input = ','.join(map(str, row[feature_names].values))
    print(f"\nRow {i} (DataFrame index: {idx}, Actual Class: {row['Class']}):")
    print(f"CSV input (first 5 values): {csv_input[:50]}...")
    print(f"Expected probability (local): {local_sample_probs[i]:.6f}")

print("\n" + "="*60)
print("COMPARISON:")
print("="*60)
print("If endpoint returns different probabilities, check:")
print("1. Feature order matches exactly")
print("2. Data scaling is correct")
print("3. Model is the same (same training data)")

