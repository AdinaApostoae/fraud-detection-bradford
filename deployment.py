import sagemaker
from sagemaker.xgboost import XGBoost
from sagemaker.inputs import TrainingInput
import boto3
import pandas as pd  # Fixed: Import pd for load df_clean in test
import numpy as np
from sklearn.preprocessing import StandardScaler

def deploy_to_sagemaker(bucket_name, role_arn, cleanup=True):
    """
    Submit training job và deploy endpoint.
    
    Args:
        bucket_name: S3 bucket name
        role_arn: SageMaker execution role ARN
        cleanup: If True, delete endpoint and model after testing to avoid costs.
                 If False, keep endpoint running (useful for production/testing).
    """
    # Explicit region setup
    boto_session = boto3.Session(region_name='eu-west-2')
    session = sagemaker.Session(boto_session=boto_session, default_bucket=bucket_name)
    
    role = role_arn
    
    prefix = 'fraud'
    
    train_input = TrainingInput(s3_data=f's3://{bucket_name}/{prefix}/train.csv', content_type='csv')
    validation_input = TrainingInput(s3_data=f's3://{bucket_name}/{prefix}/test.csv', content_type='csv')
    
    # Training Job
    xgboost = XGBoost(
        entry_point='train_xgb.py',
        source_dir='sagemaker_code',  # Use separate directory to avoid requirements.txt conflicts
        role=role,
        framework_version='1.7-1',  # Compatible with latest SDK
        py_version='py3',
        instance_type='ml.m5.large',
        instance_count=1,
        sagemaker_session=session,
        hyperparameters={
            'num_round': 100,
            'objective': 'binary:logistic',
            'eval_metric': 'aucpr'
        }
    )
    
    xgboost.fit({'train': train_input, 'validation': validation_input})
    print("Training job completed.")
    
    # Create model with inference script
    from sagemaker.xgboost.model import XGBoostModel
    model = XGBoostModel(
        model_data=xgboost.model_data,
        role=role,
        entry_point='inference.py',
        source_dir='sagemaker_code',
        framework_version='1.7-1',
        py_version='py3',
        sagemaker_session=session
    )
    
    # Deploy Endpoint
    predictor = model.deploy(
        initial_instance_count=1, 
        instance_type='ml.m5.large'
    )
    
    # Test inference (32 features: Time, V1-V28, Amount, Log_Amount, Hour)
    # Use a sample row from train.csv to ensure correct format
    train_df = pd.read_csv('train.csv')
    X_test = train_df.drop('Class', axis=1).iloc[0:1].values  # Get first row as numpy array
    print(f"Test row shape: {X_test.shape}, Expected: (1, 32)")
    print(f"Number of features: {X_test.shape[1]}")
    # Convert to CSV format (comma-separated values, no header)
    csv_data = ','.join(map(str, X_test[0]))
    # Endpoint will handle scaling internally via inference.py
    result = predictor.predict(csv_data, initial_args={'ContentType': 'text/csv'})
    print(f"Sample Fraud Probability: {result}")
    
    # Cleanup to avoid costs (optional)
    if cleanup:
        predictor.delete_model()
        predictor.delete_endpoint()
        print("Endpoint deleted to avoid costs.")
    else:
        print(f"\n✓ Endpoint is still running!")
        print(f"  Endpoint name: {predictor.endpoint_name}")
        print(f"  You can use it for predictions now.")
        print(f"  ⚠️  Remember to delete it manually to avoid costs:")
        print(f"     predictor.delete_endpoint()")
        print(f"     predictor.delete_model()")
    
    return predictor

if __name__ == "__main__":
    bucket = 'fraud-detection-bradford-eu-west-2'  # Thay bằng bucket thật
    role = 'arn:aws:iam::536270449354:role/SageMakerFraudRole'  # Thay bằng role ARN
    # Upload CSV nếu chưa
    s3 = boto3.client('s3', region_name='eu-west-2')
    s3.upload_file('train.csv', bucket, 'fraud/train.csv')
    s3.upload_file('test.csv', bucket, 'fraud/test.csv')
    
    # Set cleanup=False to keep endpoint running for production/testing
    # Set cleanup=True to delete endpoint after testing (saves costs)
    predictor = deploy_to_sagemaker(bucket, role, cleanup=False)