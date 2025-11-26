from data_preparation import load_and_clean_data, feature_engineering, exploratory_analysis
from model_training import prepare_data, train_model, evaluate_model, save_model_and_data

# from deployment import deploy_to_sagemaker  # Comment tạm để tránh import error

def main():
    # Phase 1: Data Preparation & EDA
    print("=== Phase 1: Data Preparation & EDA ===")
    file_path = 'creditcard.csv'
    df_clean = load_and_clean_data(file_path)
    df_clean = feature_engineering(df_clean)
    df_clean = exploratory_analysis(df_clean)
    
    # Phase 2: Model Training & Evaluation
    print("\n=== Phase 2: Model Training & Evaluation ===")
    X_train, y_train, X_test, y_test, scaler, feature_names = prepare_data(df_clean)  # Nhận thêm feature_names
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, feature_names)  # Truyền feature_names
    save_model_and_data(model, X_train, y_train, X_test, y_test, scaler, feature_names)  # Truyền feature_names
    
    # Phase 3: AWS Deployment (Comment tạm)
    print("\n=== Phase 3: AWS SageMaker Deployment ===")
    print("Skipped - Uncomment import and run when AWS is set up.")

if __name__ == "__main__":
    main()