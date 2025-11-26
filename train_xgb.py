import argparse
import os
import pandas as pd
from xgboost import XGBClassifier

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_round', type=int, default=100)
    args, _ = parser.parse_known_args()

    # Load data từ S3 (SageMaker mount /opt/ml/input/data)
    train = pd.read_csv('/opt/ml/input/data/train/train.csv')
    X_train = train.drop('Class', axis=1)
    y_train = train['Class']

    model = XGBClassifier(n_estimators=args.num_round, objective='binary:logistic')
    model.fit(X_train, y_train)

    # Save model in XGBoost native format (required by SageMaker XGBoost container)
    model_path = os.path.join('/opt/ml/model', 'xgboost-model')
    model.get_booster().save_model(model_path)
    print("Training complete.")