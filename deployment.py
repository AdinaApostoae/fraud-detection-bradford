import sagemaker
from sagemaker.xgboost.estimator import XGBoost
from sagemaker.inputs import TrainingInput
import boto3
# Removed: from sagemaker import get_execution_role  # Unused and causes version error

def deploy_to_sagemaker(bucket_name, role_arn):
    """Submit training job và deploy endpoint."""
    # Explicit region setup
    boto_session = boto3.Session(region_name='us-east-1')
    session = sagemaker.Session(boto_session=boto_session, default_bucket=bucket_name)
    
    role = role_arn
    
    prefix = 'fraud'
    
    train_input = TrainingInput(s3_data=f's3://{bucket_name}/{prefix}/train.csv', content_type='csv')
    validation_input = TrainingInput(s3_data=f's3://{bucket_name}/{prefix}/test.csv', content_type='csv')
    
    # Training Job
    xgboost = XGBoost(
        entry_point='train_xgb.py',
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
    
    # Deploy Endpoint
    predictor = xgboost.deploy(initial_instance_count=1, instance_type='ml.m5.large')
    
    # Test inference (sample row: 30 features from dataset)
    test_row = [[0.0, -1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 1.119593, 0.115648, -0.531419, 0.107326, -0.109135, 1.081243, -0.483632, -0.132709, 0.637492, 0.261677, 0.007184, -0.265897, -0.027419, 0.139737, 0.128539, -0.008033, -0.190115, 0.133558, -0.021053, 149.62, 4.0, 0.0]]  # Time, V1-V28, Amount, Log_Amount, Hour (adjust if needed)
    result = predictor.predict(test_row)
    print(f"Sample Fraud Probability: {result}")
    
    # Cleanup to avoid costs
    predictor.delete_model()
    predictor.delete_endpoint()
    print("Endpoint deleted to avoid costs.")


if __name__ == "__main__":
    bucket = 'fraud-detection-bradford'  # Thay bằng bucket thật
    role = 'arn:aws:iam::536270449354:role/SageMakerFraudRole'  # Thay bằng role ARN
    # Upload CSV nếu chưa
    s3 = boto3.client('s3', region_name='us-east-1')
    s3.upload_file('train.csv', bucket, 'fraud/train.csv')
    s3.upload_file('test.csv', bucket, 'fraud/test.csv')
    predictor = deploy_to_sagemaker(bucket, role)
    # Test sample (thêm nếu cần)
    test_row = [[0.0, -1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 1.119593, 0.115648, -0.531419, 0.107326, 
                 -0.109135, 1.081243, -0.483632, -0.132709, 0.637492, 0.261677, 0.007184, -0.265897, -0.027419, 0.139737, 
                 0.128539, -0.008033, -0.190115, 0.133558, -0.021053, 149.62, 5.0, 0.0]]  # Scaled sample (adjust for your features)
    result = predictor.predict(test_row)
    print(f"Sample Fraud Probability: {result}")
    # Cleanup
    predictor.delete_endpoint(delete_endpoint_config=True)
    print("Cleanup complete - no costs.")