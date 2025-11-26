import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_recall_curve, auc, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def prepare_data(df_clean):
    """Prepare X/y, split original và resampled. Return feature names."""
    X = df_clean.drop(['Class', 'Cluster'], axis=1)
    y = df_clean['Class']
    feature_names = X.columns.tolist()  # Lấy tên columns cho importance
    
    # Original split (for realistic eval)
    X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale original
    scaler = StandardScaler()
    X_train_orig_scaled = scaler.fit_transform(X_train_orig)
    X_test_orig_scaled = scaler.transform(X_test_orig)
    
    # SMOTE on train only
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_orig_scaled, y_train_orig)
    print("After SMOTE on train:", Counter(y_train_res))
    
    return (X_train_res, y_train_res, X_test_orig_scaled, y_test_orig, scaler, feature_names)

def train_model(X_train, y_train):
    """Train XGBoost."""
    model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, feature_names):
    """Evaluate: Balanced (if provided) và original. Use feature_names for importance."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    print("Classification Report:\n", classification_report(y_test, y_pred))
    
    # AUPRC
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    auprc = auc(recall, precision)
    print(f"AUPRC: {auprc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    # Plot PR Curve
    plt.figure(figsize=(6,4))
    plt.plot(recall, precision, label=f'AUPRC = {auprc:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.savefig('pr_curve.png')
    plt.show()
    
    # Feature Importance (sử dụng feature_names)
    importances = pd.DataFrame({'Feature': feature_names, 'Importance': model.feature_importances_}).sort_values('Importance', ascending=False).head(10)
    sns.barplot(data=importances, x='Importance', y='Feature')
    plt.title('Top 10 Feature Importances')
    plt.savefig('feature_importance.png')
    plt.show()
    
    return auprc, roc_auc

def save_model_and_data(model, X_train_orig, y_train_orig, X_test_orig, y_test_orig, scaler, feature_names):
    """Save model và export CSV cho AWS."""
    model.save_model('fraud_model.xgb')
    print("Model saved as 'fraud_model.xgb'")
    
    # Export train/test CSV (no index, Class last)
    train_df = pd.DataFrame(X_train_orig, columns=feature_names)  # Use feature_names
    train_df['Class'] = y_train_orig
    train_df.to_csv('train.csv', index=False)
    
    test_df = pd.DataFrame(X_test_orig, columns=feature_names)  # Use feature_names
    test_df['Class'] = y_test_orig
    test_df.to_csv('test.csv', index=False)
    print("Train/test CSV saved for AWS.")

if __name__ == "__main__":
    # Test standalone
    df_clean = pd.read_csv('creditcard_clean.csv')
    X_train, y_train, X_test, y_test, scaler, feature_names = prepare_data(df_clean)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, feature_names)
    save_model_and_data(model, X_train, y_train, X_test, y_test, scaler, feature_names)