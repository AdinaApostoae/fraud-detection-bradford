
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from collections import Counter

def load_and_clean_data(file_path):
    """Load dataset và cleaning outliers."""
    df = pd.read_csv(file_path)
    print(f"Dataset shape: {df.shape}")
    print(df.head())
    print(df.info())
    
    # Remove outliers on Amount (>99th percentile)
    percentile_99 = df['Amount'].quantile(0.99)
    df_clean = df[df['Amount'] <= percentile_99].copy()
    print(f"After outlier removal: {df_clean.shape}")
    return df_clean

def feature_engineering(df_clean):
    """Feature engineering: Log_Amount, Hour."""
    df_clean['Log_Amount'] = np.log(df_clean['Amount'] + 1)
    df_clean['Hour'] = pd.to_datetime(df_clean['Time'], unit='s').dt.hour
    print("\nFeatures description:")
    print(df_clean.describe())
    return df_clean

def exploratory_analysis(df_clean):
    """EDA: Class dist, trends, clustering."""
    # Class Distribution
    class_dist = df_clean['Class'].value_counts(normalize=True)
    print("Class Distribution:\n", class_dist)
    plt.figure(figsize=(6,4))
    class_dist.plot(kind='bar')
    plt.title('Class Distribution (Fraud: 1, Normal: 0)')
    plt.ylabel('Proportion')
    plt.savefig('class_dist.png')
    plt.show()
    
    # Trend: Amount by Class
    plt.figure(figsize=(8,5))
    df_clean.boxplot(column='Amount', by='Class')
    plt.title('Transaction Amount Distribution by Class')
    plt.suptitle('')
    plt.savefig('amount_by_class.png')
    plt.show()
    
    # Clustering on V1-V4
    features_cluster = ['V1', 'V2', 'V3', 'V4']
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(df_clean[features_cluster])
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    df_clean['Cluster'] = kmeans.fit_predict(X_cluster)
    
    cluster_fraud = pd.crosstab(df_clean['Cluster'], df_clean['Class'], normalize='index')
    print("Fraud distribution by Cluster:\n", cluster_fraud)
    sns.heatmap(cluster_fraud, annot=True, cmap='Blues')
    plt.title('Fraud Proportion in Clusters')
    plt.savefig('cluster_fraud.png')
    plt.show()
    
    print("\nPrep Pipeline Summary:")
    print("- Cleaning: Removed outliers on Amount")
    print("- Engineering: Added Log_Amount, Hour")
    print("- Ready for modeling: Shape", df_clean.shape)
    
    return df_clean

if __name__ == "__main__":
    # Test standalone
    file_path = 'creditcard.csv'
    df_clean = load_and_clean_data(file_path)
    df_clean = feature_engineering(df_clean)
    df_clean = exploratory_analysis(df_clean)
    df_clean.to_csv('creditcard_clean.csv', index=False)