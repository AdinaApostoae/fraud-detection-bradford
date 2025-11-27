import streamlit as st
import pandas as pd
import numpy as np
import boto3
import json
import sagemaker
from sagemaker.predictor import Predictor
from sagemaker.serializers import CSVSerializer
from sagemaker.deserializers import JSONDeserializer

# Page config
st.set_page_config(
    page_title="Fraud Detection Model Tester",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Fraud Detection Model Tester")
st.markdown("Test your SageMaker fraud detection model with custom data")

# Configuration
st.sidebar.header("⚙️ Configuration")

# SageMaker Endpoint Configuration
endpoint_name = st.sidebar.text_input(
    "SageMaker Endpoint Name",
    value="sagemaker-xgboost-2025-11-26-23-00-30-000",
    help="Enter your SageMaker endpoint name"
)

region = st.sidebar.selectbox(
    "AWS Region",
    ["eu-west-2", "us-east-1", "us-west-2"],
    index=0
)

# Initialize predictor (lazy loading)
@st.cache_resource
def get_predictor(endpoint_name, region):
    """Initialize SageMaker predictor."""
    try:
        # Create SageMaker session with proper region
        boto_session = boto3.Session(region_name=region)
        sagemaker_session = sagemaker.Session(boto_session=boto_session)
        
        predictor = Predictor(
            endpoint_name=endpoint_name,
            serializer=CSVSerializer(),
            deserializer=JSONDeserializer(),
            sagemaker_session=sagemaker_session
        )
        return predictor, None
    except Exception as e:
        return None, str(e)

# Main content
tab1, tab2, tab3 = st.tabs(["📝 Manual Input", "📁 Upload CSV", "📊 Batch Test"])

# Feature names (32 features)
feature_names = [
    "Time", "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28", "Amount", "Log_Amount", "Hour"
]

with tab1:
    st.header("Manual Input Test")
    st.markdown("Enter transaction features manually to test the model")
    
    # Create input form
    col1, col2 = st.columns(2)
    
    inputs = {}
    with col1:
        inputs["Time"] = st.number_input("Time", value=0.0, step=0.1)
        for i in range(1, 15):  # V1-V14
            inputs[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.0001, format="%.4f")
        inputs["Amount"] = st.number_input("Amount", value=0.0, step=0.01)
    
    with col2:
        for i in range(15, 29):  # V15-V28
            inputs[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.0001, format="%.4f")
        inputs["Log_Amount"] = st.number_input("Log_Amount", value=0.0, step=0.01)
        inputs["Hour"] = st.number_input("Hour", value=0.0, step=1.0)
    
    # Verify all features are present
    missing = [f for f in feature_names if f not in inputs]
    if missing:
        st.warning(f"⚠️ Missing features: {missing}")
    
    # Ground truth (optional)
    actual_class = st.selectbox(
        "Actual Class (for comparison - optional)",
        ["Unknown", "Normal (0)", "Fraud (1)"],
        help="Select the actual class if you know it, for comparison"
    )
    
    if st.button("🔮 Predict", type="primary"):
        # Get predictor
        predictor, error = get_predictor(endpoint_name, region)
        
        if error:
            st.error(f"❌ Error connecting to endpoint: {error}")
        else:
            try:
                # Prepare input data in correct order
                input_data = [inputs[name] for name in feature_names]
                csv_input = ','.join(map(str, input_data))
                
                # Predict
                with st.spinner("Predicting..."):
                    result = predictor.predict(csv_input)
                
                # Parse result
                if isinstance(result, dict):
                    prob = result.get('probabilities', [result])[0]
                elif isinstance(result, list):
                    prob = result[0] if isinstance(result[0], (int, float)) else float(str(result[0]).strip('[]'))
                else:
                    prob = float(str(result).strip('[]'))
                
                # Display results
                st.success("✅ Prediction completed!")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Fraud Probability", f"{prob:.6f}")
                
                with col2:
                    fraud_percentage = prob * 100
                    st.metric("Fraud Risk", f"{fraud_percentage:.4f}%")
                
                with col3:
                    prediction = "Fraud" if prob > 0.5 else "Normal"
                    st.metric("Prediction", prediction)
                
                # Visual indicator
                st.progress(prob, text=f"Risk Level: {fraud_percentage:.2f}%")
                
                # Comparison with ground truth
                if actual_class != "Unknown":
                    actual_value = 1 if "Fraud" in actual_class else 0
                    predicted_value = 1 if prob > 0.5 else 0
                    
                    st.markdown("---")
                    st.subheader("📊 Comparison with Ground Truth")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write(f"**Actual:** {'Fraud' if actual_value == 1 else 'Normal'}")
                    with col2:
                        st.write(f"**Predicted:** {'Fraud' if predicted_value == 1 else 'Normal'}")
                    with col3:
                        if actual_value == predicted_value:
                            st.success("✅ Correct!")
                        else:
                            st.error("❌ Incorrect")
                
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
                st.exception(e)

with tab2:
    st.header("Upload CSV File")
    st.markdown("Upload a CSV file with transaction data to test")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="CSV should have 32 features: Time, V1-V28, Amount, Log_Amount, Hour. Optional: Class column for comparison"
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            
            # Check if Class column exists
            has_class = 'Class' in df.columns
            
            if has_class:
                st.info(f"📊 Found {len(df)} rows with Class column for comparison")
                X = df.drop('Class', axis=1)
                y_true = df['Class']
            else:
                st.info(f"📊 Found {len(df)} rows (no Class column - predictions only)")
                X = df
                y_true = None
            
            # Check columns
            expected_cols = set(feature_names)
            actual_cols = set(X.columns)
            
            if expected_cols != actual_cols:
                st.warning(f"⚠️ Column mismatch. Expected: {len(expected_cols)}, Got: {len(actual_cols)}")
                st.write("Expected columns:", sorted(expected_cols))
                st.write("Your columns:", sorted(actual_cols))
            else:
                st.success(f"✅ All {len(feature_names)} features found!")
                
                # Reorder columns to match feature_names order (CRITICAL!)
                X = X[feature_names]
                st.info(f"📋 Columns reordered to match training data order")
                
                if st.button("🔮 Predict All", type="primary"):
                    predictor, error = get_predictor(endpoint_name, region)
                    
                    if error:
                        st.error(f"❌ Error: {error}")
                    else:
                        predictions = []
                        progress_bar = st.progress(0)
                        
                        for idx, row in X.iterrows():
                            # Now columns are in correct order, just get values
                            csv_input = ','.join(map(str, row.values))
                            
                            try:
                                result = predictor.predict(csv_input)
                                
                                # Parse result - endpoint returns JSON string
                                import json
                                if isinstance(result, str):
                                    try:
                                        result_dict = json.loads(result)
                                        prob = result_dict.get('probabilities', [0])[0]
                                    except:
                                        # Fallback: try to parse as number
                                        prob = float(result.strip('[]'))
                                elif isinstance(result, dict):
                                    prob = result.get('probabilities', [0])[0]
                                elif isinstance(result, list):
                                    prob = result[0] if len(result) > 0 else 0.0
                                else:
                                    prob = float(result) if isinstance(result, (int, float)) else 0.0
                                
                                predictions.append(prob)
                            except Exception as e:
                                st.warning(f"Error predicting row {idx}: {e}")
                                predictions.append(None)
                            
                            progress_bar.progress((idx + 1) / len(X))
                        
                        # Create results dataframe
                        results_df = X.copy()
                        results_df['Predicted_Probability'] = predictions
                        
                        # Allow custom threshold
                        threshold = st.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.01, 
                                            help="Probability threshold for classifying as Fraud (1)")
                        results_df['Predicted_Class'] = [1 if p > threshold else 0 if p is not None else None for p in predictions]
                        
                        # Show probability statistics
                        if predictions:
                            min_prob = min([p for p in predictions if p is not None])
                            max_prob = max([p for p in predictions if p is not None])
                            avg_prob = sum([p for p in predictions if p is not None]) / len([p for p in predictions if p is not None])
                            st.info(f"📊 Probability stats: Min={min_prob:.6f}, Max={max_prob:.6f}, Avg={avg_prob:.6f}")
                        
                        if has_class:
                            results_df['Actual_Class'] = y_true
                            results_df['Correct'] = results_df['Predicted_Class'] == results_df['Actual_Class']
                            
                            # Metrics
                            correct = results_df['Correct'].sum()
                            total = len(results_df[results_df['Correct'].notna()])
                            accuracy = correct / total if total > 0 else 0
                            
                            st.success(f"✅ Completed! Accuracy: {accuracy:.2%} ({correct}/{total})")
                            
                            # Display results
                            st.dataframe(results_df[['Predicted_Probability', 'Predicted_Class', 'Actual_Class', 'Correct']])
                            
                            # Download results
                            csv_results = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results CSV",
                                data=csv_results,
                                file_name="fraud_predictions.csv",
                                mime="text/csv"
                            )
                        else:
                            st.success(f"✅ Completed {len(predictions)} predictions!")
                            st.dataframe(results_df[['Predicted_Probability', 'Predicted_Class']])
                            
                            # Download results
                            csv_results = results_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results CSV",
                                data=csv_results,
                                file_name="fraud_predictions.csv",
                                mime="text/csv"
                            )
        
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
            st.exception(e)

with tab3:
    st.header("Batch Test with Test Dataset")
    st.markdown("Test the model with the test.csv file and compare with ground truth")
    
    if st.button("🔮 Run Batch Test", type="primary"):
        try:
            # Load test data
            test_df = pd.read_csv('test.csv')
            
            if 'Class' not in test_df.columns:
                st.error("❌ test.csv must have a 'Class' column")
            else:
                # Reorder columns to match feature_names order (CRITICAL!)
                test_df = test_df[feature_names]
                st.info(f"📋 Columns reordered to match training data order")
                
                predictor, error = get_predictor(endpoint_name, region)
                
                if error:
                    st.error(f"❌ Error: {error}")
                else:
                    predictions = []
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for idx, row in X_test.iterrows():
                        # Now columns are in correct order, just get values
                        csv_input = ','.join(map(str, row.values))
                        
                        try:
                            result = predictor.predict(csv_input)
                            
                            # Parse result
                            if isinstance(result, dict):
                                prob = result.get('probabilities', [result])[0]
                            elif isinstance(result, list):
                                prob = result[0] if isinstance(result[0], (int, float)) else float(str(result[0]).strip('[]'))
                            else:
                                prob = float(str(result).strip('[]'))
                            
                            predictions.append(prob)
                        except Exception as e:
                            st.warning(f"Error predicting row {idx}: {e}")
                            predictions.append(None)
                        
                        progress_bar.progress((idx + 1) / len(X_test))
                        status_text.text(f"Processing {idx + 1}/{len(X_test)}")
                    
                    # Calculate metrics
                    y_pred = [1 if p > 0.5 else 0 if p is not None else None for p in predictions]
                    y_pred_clean = [p for p in y_pred if p is not None]
                    y_test_clean = y_test[:len(y_pred_clean)].values
                    
                    correct = sum(1 for i in range(len(y_pred_clean)) if y_pred_clean[i] == y_test_clean[i])
                    accuracy = correct / len(y_pred_clean) if len(y_pred_clean) > 0 else 0
                    
                    # Confusion matrix
                    from sklearn.metrics import confusion_matrix, classification_report
                    cm = confusion_matrix(y_test_clean, y_pred_clean)
                    
                    st.success(f"✅ Completed! Accuracy: {accuracy:.2%}")
                    
                    # Display metrics
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Samples", len(y_test_clean))
                    with col2:
                        st.metric("Correct", correct)
                    with col3:
                        st.metric("Incorrect", len(y_test_clean) - correct)
                    with col4:
                        st.metric("Accuracy", f"{accuracy:.2%}")
                    
                    # Confusion Matrix
                    st.subheader("📊 Confusion Matrix")
                    cm_df = pd.DataFrame(
                        cm,
                        index=['Actual Normal', 'Actual Fraud'],
                        columns=['Predicted Normal', 'Predicted Fraud']
                    )
                    st.dataframe(cm_df)
                    
                    # Classification Report
                    st.subheader("📈 Classification Report")
                    report = classification_report(y_test_clean, y_pred_clean, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df)
                    
                    # Results table
                    results_df = test_df.copy()
                    results_df['Predicted_Probability'] = predictions[:len(test_df)]
                    results_df['Predicted_Class'] = y_pred[:len(test_df)]
                    results_df['Correct'] = results_df['Predicted_Class'] == results_df['Class']
                    
                    st.subheader("📋 Detailed Results")
                    st.dataframe(results_df[['Predicted_Probability', 'Predicted_Class', 'Class', 'Correct']].head(20))
                    
                    # Download results
                    csv_results = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Full Results CSV",
                        data=csv_results,
                        file_name="batch_test_results.csv",
                        mime="text/csv"
                    )
        
        except FileNotFoundError:
            st.error("❌ test.csv file not found in current directory")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Make sure your SageMaker endpoint is running and the endpoint name is correct!")

