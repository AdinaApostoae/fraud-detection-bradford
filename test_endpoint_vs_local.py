"""
Test và so sánh predictions từ local model vs SageMaker endpoint
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from collections import Counter
import sagemaker
import boto3
from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer
import json

# Configuration
ENDPOINT_NAME = "sagemaker-xgboost-2025-11-27-00-27-52-068"  # Update với endpoint name của bạn
REGION = "eu-west-2"

# Load test sample
print("="*60)
print("LOADING TEST DATA")
print("="*60)
sample_df = pd.read_csv('test_sample.csv')
feature_names = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", 
    "Amount", "Log_Amount", "Hour"
]

print(f"Test samples: {len(sample_df)}")
print(f"Class distribution: {sample_df['Class'].value_counts().sort_index().to_dict()}")

# Train local model (same as SageMaker)
print("\n" + "="*60)
print("TRAINING LOCAL MODEL")
print("="*60)
train_df = pd.read_csv('train.csv')
X_train = train_df[feature_names].values
y_train = train_df['Class'].values

# Calculate class weights (same as SageMaker)
class_counts = Counter(y_train)
total = len(y_train)
weight_for_0 = total / (2.0 * class_counts[0])
weight_for_1 = total / (2.0 * class_counts[1])
scale_pos_weight = weight_for_1 / weight_for_0

print(f"Class distribution: {class_counts}")
print(f"Scale pos weight: {scale_pos_weight:.4f}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = XGBClassifier(
    n_estimators=100, 
    objective='binary:logistic', 
    random_state=42,
    scale_pos_weight=scale_pos_weight
)
model.fit(X_train_scaled, y_train)
print("✓ Local model trained")

# Predict locally
print("\n" + "="*60)
print("LOCAL PREDICTIONS")
print("="*60)
X_sample = sample_df[feature_names].values
y_sample = sample_df['Class'].values
X_sample_scaled = scaler.transform(X_sample)

local_probs = model.predict_proba(X_sample_scaled)[:, 1]
local_preds = (local_probs > 0.5).astype(int)

# Connect to endpoint
print("\n" + "="*60)
print("CONNECTING TO SAGEMAKER ENDPOINT")
print("="*60)
try:
    boto_session = boto3.Session(region_name=REGION)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    
    predictor = Predictor(
        endpoint_name=ENDPOINT_NAME,
        serializer=CSVSerializer(),
        deserializer=JSONDeserializer(),
        sagemaker_session=sagemaker_session
    )
    print(f"✓ Connected to endpoint: {ENDPOINT_NAME}")
except Exception as e:
    print(f"❌ Error connecting to endpoint: {e}")
    print("\n⚠️  Make sure:")
    print(f"   1. Endpoint '{ENDPOINT_NAME}' is running")
    print(f"   2. Endpoint name is correct")
    print(f"   3. Region is correct: {REGION}")
    exit(1)

# Predict with endpoint
print("\n" + "="*60)
print("ENDPOINT PREDICTIONS")
print("="*60)
endpoint_probs = []
endpoint_preds = []

for i, row in sample_df.iterrows():
    csv_input = ','.join(map(str, row[feature_names].values))
    
    try:
        result = predictor.predict(csv_input, initial_args={'ContentType': 'text/csv'})
        
        # Parse result
        if isinstance(result, str):
            try:
                result_dict = json.loads(result)
                prob = result_dict.get('probabilities', [0])[0]
            except:
                prob = float(result.strip('[]'))
        elif isinstance(result, dict):
            prob = result.get('probabilities', [0])[0]
        elif isinstance(result, list):
            prob = result[0] if len(result) > 0 else 0.0
        else:
            prob = float(result) if isinstance(result, (int, float)) else 0.0
        
        endpoint_probs.append(prob)
        endpoint_preds.append(1 if prob > 0.5 else 0)
        
    except Exception as e:
        print(f"❌ Error predicting row {i}: {e}")
        endpoint_probs.append(None)
        endpoint_preds.append(None)

# Compare results
print("\n" + "="*60)
print("COMPARISON: LOCAL vs ENDPOINT")
print("="*60)

results = pd.DataFrame({
    'Actual_Class': y_sample,
    'Local_Probability': local_probs,
    'Local_Predicted': local_preds,
    'Endpoint_Probability': endpoint_probs,
    'Endpoint_Predicted': endpoint_preds,
    'Local_Correct': (y_sample == local_preds),
    'Endpoint_Correct': (y_sample == endpoint_preds) if None not in endpoint_preds else [False]*len(y_sample)
})

print(results.to_string(index=False))

# Statistics
print("\n" + "="*60)
print("STATISTICS")
print("="*60)
print(f"Local Accuracy: {results['Local_Correct'].sum()}/10")
if None not in endpoint_preds:
    print(f"Endpoint Accuracy: {results['Endpoint_Correct'].sum()}/10")

# Probability comparison
print("\nProbability Comparison:")
for i in range(len(results)):
    local_p = results.iloc[i]['Local_Probability']
    endpoint_p = results.iloc[i]['Endpoint_Probability']
    if endpoint_p is not None:
        diff = abs(local_p - endpoint_p)
        print(f"Row {i} (Class={results.iloc[i]['Actual_Class']:.0f}): "
              f"Local={local_p:.6f}, Endpoint={endpoint_p:.6f}, Diff={diff:.6f}")

# Check if predictions match
if None not in endpoint_preds:
    match_count = sum(1 for i in range(len(results)) 
                     if results.iloc[i]['Local_Predicted'] == results.iloc[i]['Endpoint_Predicted'])
    print(f"\nPrediction Match: {match_count}/10 rows have same prediction")

