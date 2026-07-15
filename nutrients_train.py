import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.utils import shuffle
from sklearn.impute import SimpleImputer
import pickle

# ==========================
# LOAD DATA
# ==========================
print("📊 LOADING DATA...")
df = pd.read_csv(r'C:\Users\vardh\Desktop\Master Cheif\vegetables_110_nutrients.csv')
veg_col = df.select_dtypes(include='object').columns[0]
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"Dataset Shape: {df.shape}")
print(f"Vegetable Column: {veg_col}")
print(f"Number of Numeric Columns: {len(num_cols)}")
print(f"Sample Vegetable Names: {df[veg_col].head().tolist()}")

# Check for missing values
print(f"\n🔍 CHECKING FOR MISSING VALUES...")
missing_values = df[num_cols].isnull().sum()
total_missing = missing_values.sum()
print(f"Total missing values in numeric columns: {total_missing}")

# Clean vegetable names
df[veg_col] = df[veg_col].str.lower().str.replace(r'[^a-z\s]', '', regex=True)

# ==========================
# HANDLE MISSING VALUES - IMPROVED APPROACH
# ==========================
print(f"\n🔄 HANDLING MISSING VALUES...")

# Identify columns with too many missing values (more than 50%)
high_missing_cols = missing_values[missing_values > len(df) * 0.5].index.tolist()
print(f"Columns with >50% missing values ({len(high_missing_cols)}): {high_missing_cols}")

# Remove columns with too many missing values
if high_missing_cols:
    print(f"Removing {len(high_missing_cols)} columns with >50% missing values")
    num_cols = [col for col in num_cols if col not in high_missing_cols]
    print(f"Remaining numeric columns: {len(num_cols)}")

# Impute remaining missing values with median
imputer = SimpleImputer(strategy='median')
df[num_cols] = imputer.fit_transform(df[num_cols])

# Verify no more missing values
remaining_missing = df[num_cols].isnull().sum().sum()
print(f"Remaining missing values after imputation: {remaining_missing}")

# ==========================
# SCALE NUMERIC FEATURES
# ==========================
print(f"\n🔢 SCALING NUMERIC FEATURES...")
scaler = StandardScaler()
X_num_scaled = scaler.fit_transform(df[num_cols])
print(f"Scaled Numeric Features Shape: {X_num_scaled.shape}")

# ==========================
# CLUSTERING FEATURES - WITH BETTER CLUSTER CONFIGURATION
# ==========================
print(f"\n🎯 CREATING CLUSTERS...")

# Determine optimal number of clusters based on data size
n_samples = len(df)
n_clusters = min(4, n_samples // 10)  # More conservative clustering
print(f"Using {n_clusters} clusters for {n_samples} samples")

kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=50)
clusters = kmeans.fit_predict(X_num_scaled)
df['Cluster'] = clusters

print(f"Cluster Distribution:")
cluster_counts = df['Cluster'].value_counts().sort_index()
for cluster, count in cluster_counts.items():
    print(f"  Cluster {cluster}: {count} samples ({count/len(df)*100:.1f}%)")

# Check if any cluster has only 1 member
single_member_clusters = cluster_counts[cluster_counts == 1]
if len(single_member_clusters) > 0:
    print(f"⚠️  Warning: {len(single_member_clusters)} clusters have only 1 member")

# One-hot encode cluster membership for features
cluster_onehot = pd.get_dummies(df['Cluster'], prefix='cluster').values
print(f"One-hot Encoded Clusters Shape: {cluster_onehot.shape}")

# ==========================
# TF-IDF VECTORIZATION
# ==========================
print(f"\n📝 PROCESSING TEXT FEATURES...")
vectorizer = TfidfVectorizer(max_features=100)  # Reduced features for smaller dataset
X_text = vectorizer.fit_transform(df[veg_col]).toarray()
print(f"TF-IDF Features Shape: {X_text.shape}")
print(f"Vocabulary Size: {len(vectorizer.vocabulary_)}")

# ==========================
# COMBINE ALL FEATURES
# ==========================
print(f"\n🔗 COMBINING FEATURES...")
X = np.hstack([X_num_scaled, X_text, cluster_onehot])
y = df['Cluster'].values

print(f"Final Feature Matrix Shape: {X.shape}")
print(f"Target Variable Shape: {y.shape}")
print(f"Feature Breakdown:")
print(f"  Numeric Features: {X_num_scaled.shape[1]}")
print(f"  Text Features: {X_text.shape[1]}")
print(f"  Cluster Features: {cluster_onehot.shape[1]}")
print(f"  Total Features: {X.shape[1]}")

# Shuffle data
X, y = shuffle(X, y, random_state=42)

# ==========================
# TRAIN / TEST SPLIT - WITH ERROR HANDLING
# ==========================
print(f"\n📊 SPLITTING DATA...")

# Check if we can use stratified split
min_cluster_size = cluster_counts.min()
if min_cluster_size >= 2:
    # Use stratified split if all clusters have at least 2 members
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Using stratified train-test split")
else:
    # Use regular split if some clusters have only 1 member
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("Using regular train-test split (stratify not possible)")

print(f"Training Set: {X_train.shape[0]} samples")
print(f"Test Set: {X_test.shape[0]} samples")
print(f"Training Features: {X_train.shape[1]}")
print(f"Test Features: {X_test.shape[1]}")

# ==========================
# MULTINOMIAL LOGISTIC REGRESSION
# ==========================
print(f"\n🤖 TRAINING LOGISTIC REGRESSION MODEL...")
clf = LogisticRegression(
    multi_class='multinomial', 
    solver='lbfgs', 
    max_iter=2000,  # Reduced for smaller dataset
    C=1.0,  # More regularization for smaller dataset
    random_state=42
)
clf.fit(X_train, y_train)

print(f"Model Training Completed")
print(f"Number of Classes: {len(clf.classes_)}")
print(f"Model Coefficients Shape: {clf.coef_.shape}")

# ==========================
# EVALUATION
# ==========================
print(f"\n📈 MODEL EVALUATION...")
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=" * 60)
print("📊 PERFORMANCE METRICS")
print("=" * 60)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Error Rate: {(1 - accuracy) * 100:.2f}%")

print(f"\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Training accuracy
y_train_pred = clf.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
print(f"Training Error Rate: {(1 - train_accuracy) * 100:.2f}%")

# Overfitting analysis
overfitting_gap = (train_accuracy - accuracy) * 100
print(f"Overfitting Gap (Train-Test): {overfitting_gap:.2f}%")

# ==========================
# MODEL DETAILS
# ==========================
print(f"\n🔍 MODEL DETAILS")
print("=" * 60)
print(f"Algorithm: Logistic Regression (Multinomial)")
print(f"Solver: lbfgs")
print(f"Max Iterations: 2000")
print(f"Regularization (C): 1.0")
print(f"Random State: 42")

# ==========================
# DATASET SUMMARY
# ==========================
print(f"\n📋 DATASET SUMMARY")
print("=" * 60)
print(f"Total Samples: {len(df)}")
print(f"Total Features: {X.shape[1]}")
print(f"Number of Clusters: {len(np.unique(y))}")
print(f"Test Size: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
print(f"Train Size: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")

print(f"\nFeature Types:")
print(f"  - Numeric Nutrients: {X_num_scaled.shape[1]}")
print(f"  - Text Features (TF-IDF): {X_text.shape[1]}")
print(f"  - Cluster Features: {cluster_onehot.shape[1]}")

# ==========================
# SAVE MODEL + COMPONENTS
# ==========================
print(f"\n💾 SAVING MODEL AND COMPONENTS...")
with open("veg_lr_cluster_model.pkl", "wb") as f:
    pickle.dump(clf, f)
with open("veg_lr_cluster_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("veg_lr_cluster_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("veg_lr_cluster_kmeans.pkl", "wb") as f:
    pickle.dump(kmeans, f)
with open("veg_lr_cluster_imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)

print("✅ Models saved successfully!")
print("  - veg_lr_cluster_model.pkl (Logistic Regression)")
print("  - veg_lr_cluster_vectorizer.pkl (TF-IDF Vectorizer)")
print("  - veg_lr_cluster_scaler.pkl (Standard Scaler)")
print("  - veg_lr_cluster_kmeans.pkl (KMeans Clustering)")
print("  - veg_lr_cluster_imputer.pkl (Missing Value Imputer)")

# ==========================
# FINAL SUMMARY
# ==========================
print(f"\n🎯 FINAL SUMMARY")
print("=" * 60)
print(f"Model Type: Logistic Regression with Clustering Features")
print(f"Final Test Accuracy: {accuracy * 100:.2f}%")
print(f"Final Test Error Rate: {(1 - accuracy) * 100:.2f}%")
print(f"Number of Features: {X.shape[1]}")
print(f"Number of Classes: {len(clf.classes_)}")
print(f"Training Samples: {X_train.shape[0]}")
print(f"Testing Samples: {X_test.shape[0]}")
print(f"Overfitting Gap: {overfitting_gap:.2f}%")
print(f"Missing Values Handled: {total_missing} values imputed")

print(f"\n✅ Logistic Regression model with clustering features completed successfully!")