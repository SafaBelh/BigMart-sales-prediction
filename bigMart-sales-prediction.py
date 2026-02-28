# -*- coding: utf-8 -*-
"""
BigMartSalesPrediction.py

💡 Project Overview:

Objective:
- Predict the sales of items at different BigMart outlets.
- Helps BigMart optimize inventory, pricing, and marketing.

Dataset:
- Features:
    - Item_Identifier: Unique ID for each product
    - Item_Weight: Weight of the product
    - Item_Fat_Content: Fat content category (Low Fat, Regular, etc.)
    - Item_Type: Product category (Beverages, Snacks, etc.)
    - Item_MRP: Maximum Retail Price
    - Item_Visibility: % shelf space for the item
    - Outlet_Identifier: Unique ID for each outlet
    - Outlet_Size: Size of outlet (Small, Medium, High)
    - Outlet_Location_Type: City type (Tier 1, 2, 3)
    - Outlet_Type: Type of outlet (Grocery, Supermarket, etc.)
    - Outlet_Establishment_Year: Year outlet opened
- Target:
    - Item_Outlet_Sales: Sales of the item at that outlet

Algorithm Used:
- XGBoost Regressor (Gradient Boosting for regression)
"""

# ===============================
# 1️⃣ Import Required Libraries
# ===============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from sklearn import metrics

sns.set(style='whitegrid')


# ===============================
# 2️⃣ Load Dataset
# ===============================
def load_data(path):
    """Load dataset from CSV file"""
    data = pd.read_csv(path)
    print("First 5 rows:")
    print(data.head())
    print("\nDataset Shape:", data.shape)
    print("\nDataset Info:")
    data.info()
    return data

data_path = 'Train.csv'  
big_mart_data = load_data(data_path)


# ===============================
# 3️⃣ Exploratory Data Analysis (EDA)
# ===============================
def exploratory_data_analysis(df):
    """Perform EDA: missing values, distributions, plots"""
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nStatistical Summary:\n", df.describe())

    # Target distribution
    plt.figure(figsize=(6,6))
    sns.histplot(df['Item_Outlet_Sales'], kde=True, color='blue')
    plt.title("Item Outlet Sales Distribution")
    plt.show()

    # Numerical features
    numerical_features = ['Item_Weight', 'Item_Visibility', 'Item_MRP']
    for feature in numerical_features:
        plt.figure(figsize=(6,4))
        sns.histplot(df[feature], kde=True, color='green')
        plt.title(f"{feature} Distribution")
        plt.show()

    # Categorical features
    categorical_features = ['Item_Fat_Content', 'Item_Type', 'Outlet_Size',
                            'Outlet_Location_Type', 'Outlet_Type']
    for feature in categorical_features:
        plt.figure(figsize=(8,4))
        sns.countplot(x=feature, data=df)
        plt.title(f"{feature} Countplot")
        plt.xticks(rotation=45)
        plt.show()

exploratory_data_analysis(big_mart_data)


# ===============================
# 4️⃣ Handle Missing Values 
# ===============================

# Problem: 'Outlet_Size' has missing values. We want to fill them intelligently.
# Strategy: Use the most common outlet size for that type of outlet.
# Reason: Outlet size is related to Outlet_Type (e.g., Grocery Store -> Small, Supermarket -> Medium/High)

# Step 1: Fill missing values based on the Outlet_Type

print("\nStep 1️⃣: Check missing values before filling")
print(big_mart_data['Outlet_Size'].isnull().sum(), "missing values in 'Outlet_Size'")

# Step 2: Calculate the most common (mode) Outlet_Size for each Outlet_Type
mode_of_outlet_size = big_mart_data.pivot_table(
    values='Outlet_Size',            # Column we want to fill
    columns='Outlet_Type',           # Group by Outlet_Type
    aggfunc=lambda x: x.mode()[0]    # Get the most frequent Outlet_Size in that group
)

print("\nStep 2️⃣: Most common Outlet_Size for each Outlet_Type (mode_of_outlet_size table)")
print(mode_of_outlet_size)

# Step 3: Identify rows where Outlet_Size is missing
missing_outlet_size = big_mart_data['Outlet_Size'].isnull()
print("\nStep 3️⃣: Boolean mask of missing values (True = missing)")
print(missing_outlet_size.value_counts())

print("\nStep 3️⃣: Sample rows where Outlet_Size is missing")
print(big_mart_data[missing_outlet_size].head())

# Step 4: Fill missing Outlet_Size using the mode for that Outlet_Type
big_mart_data.loc[missing_outlet_size, 'Outlet_Size'] = big_mart_data.loc[missing_outlet_size, 'Outlet_Type'].apply(
    lambda x: mode_of_outlet_size[x]
)

# Step 5: Verify missing values are filled
print("\nStep 5️⃣: Missing values after filling")
print(big_mart_data['Outlet_Size'].isnull().sum())

# Step 6: Show first few rows to verify changes
print("\nStep 6️⃣: Sample data after filling missing Outlet_Size")
print(big_mart_data.head())


# ===============================
# 5️⃣ Feature Engineering & Encoding
# ===============================
def encode_features(df):
    """Standardize and label encode categorical features"""
    # Standardize fat content
    df.replace({'Item_Fat_Content': {'low fat':'Low Fat', 'LF':'Low Fat', 'reg':'Regular'}}, inplace=True)

    # Label encode categorical columns
    label_cols = ['Item_Identifier', 'Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
                  'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']

    encoder = LabelEncoder()
    for col in label_cols:
        df[col] = encoder.fit_transform(df[col])

    print("\nEncoded dataset preview:")
    print(df.head())
    return df

big_mart_data = encode_features(big_mart_data)


# ===============================
# 6️⃣ Separate Features and Target
# ===============================
X = big_mart_data.drop(columns='Item_Outlet_Sales', axis=1)
Y = big_mart_data['Item_Outlet_Sales']

numerical_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Establishment_Year']
categorical_cols = [col for col in X.columns if col not in numerical_cols]


# ===============================
# 7️⃣ Train-Test Split
# ===============================
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)


# ===============================
# 8️⃣ Build Pipeline & Train Model
# ===============================
def build_and_train_model(X_train, Y_train, numerical_cols):
    """Build pipeline and train XGBoost Regressor"""
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_cols)
    ], remainder='passthrough')  # categorical features already encoded

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        ))
    ])

    model.fit(X_train, Y_train)
    print("\nModel training completed.")
    return model

model = build_and_train_model(X_train, Y_train, numerical_cols)


# ===============================
# 9️⃣ Model Evaluation
# ===============================
def evaluate_model(model, X_train, Y_train, X_test, Y_test):
    """Evaluate model performance"""
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    r2_train = metrics.r2_score(Y_train, train_preds)
    rmse_train = np.sqrt(metrics.mean_squared_error(Y_train, train_preds))
    r2_test = metrics.r2_score(Y_test, test_preds)
    rmse_test = np.sqrt(metrics.mean_squared_error(Y_test, test_preds))

    print(f"\nTraining R²: {r2_train:.4f}, RMSE: {rmse_train:.2f}")
    print(f"Testing R²: {r2_test:.4f}, RMSE: {rmse_test:.2f}")

    # Visualize predictions
    plt.figure(figsize=(6,4))
    plt.scatter(range(len(Y_test)), Y_test, color='blue', label='Actual')
    plt.scatter(range(len(Y_test)), test_preds, color='red', alpha=0.6, label='Predicted')
    plt.title('Predicted vs Actual Item Outlet Sales')
    plt.xlabel('Sample Index')
    plt.ylabel('Sales')
    plt.legend()
    plt.show()

    # Feature importance
    xgb_model = model.named_steps['regressor']
    plt.figure(figsize=(8,5))
    sns.barplot(x=xgb_model.feature_importances_, y=X.columns)
    plt.title("Feature Importance (XGBoost)")
    plt.show()

evaluate_model(model, X_train, Y_train, X_test, Y_test)


# ========================
# 1️⃣1️⃣ Predict New Data 
# ========================
sample_input = X_test.iloc[0:1]
predicted_sales = model.predict(sample_input)[0]
print(f"\nPredicted sales for sample input: {predicted_sales:.2f}")