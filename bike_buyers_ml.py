# ==============================================================================
# PROJECT: Bike Buyers Predictive Analytics & Machine Learning Model
# AUTHOR: Nas Analyst
# DESCRIPTION: Automates data preprocessing, feature engineering, and builds 
#              an AI classification model to predict customer purchase behavior.
# ==============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. LOAD DATASET
print("⏳ Loading dataset...")
# Note: Update the filename if your uploaded file has a different name
df = pd.read_csv('Excel Project Dataset.xlsx - bike_buyers.csv')
print(f"✅ Data loaded successfully. Shape: {df.shape[0]} rows, {df.shape[1]} columns.\n")

# 2. DATA CLEANING & PREPROCESSING
print("🧹 Cleaning data and preparing features...")
# Drop the unique identifier column 'ID' as it has no predictive power
df_clean = df.drop(columns=['ID'])

# Convert all categorical variables into numbers using Label Encoding so the AI can process them
le = LabelEncoder()
categorical_columns = ['Marital Status', 'Gender', 'Education', 'Occupation', 'Home Owner', 'Commute Distance', 'Region']

for col in categorical_columns:
    df_clean[col] = le.fit_transform(df_clean[col])

# Encode the target variable ('Purchased Bike') -> Yes = 1, No = 0
df_clean['Purchased Bike'] = df_clean['Purchased Bike'].apply(lambda x: 1 if x == 'Yes' else 0)

# 3. SPLIT DATA INTO FEATURES (X) AND TARGET (y)
X = df_clean.drop(columns=['Purchased Bike'])
y = df_clean['Purchased Bike']

# Split data into 80% Training (to let the AI learn) and 20% Testing (to evaluate the AI)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✅ Feature engineering completed. Data successfully split into Train/Test sets.\n")

# 4. TRAIN THE MACHINE LEARNING MODEL
print("🤖 Training the AI Model (Random Forest Classifier)...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("✅ AI Model training completed!\n")

# 5. MODEL EVALUATION & INSIGHTS
print("📊 Evaluating model performance on unseen test data...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("-" * 50)
print(f"🎯 OVERALL MODEL ACCURACY: {accuracy * 100:.2f}%")
print("-" * 50)
print("\n📝 DETAILED CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=['Did Not Buy Bike', 'Bought Bike']))

# 6. FEATURE IMPORTANCE (Which factors matter most to the AI?)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance Weight': importances
}).sort_values(by='Importance Weight', ascending=False)

print("\n🔑 TOP DRIVERS INFLUENCING BIKE PURCHASES:")
print(feature_importance_df.to_string(index=False))
