# 🛒 BigMart Sales Prediction using Machine Learning

![Banner](images/banner.png)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1DOrtymDFKaeujNFPtEhyZqe9FM2BqBbR?usp=sharing)

---

## 📌 Project Overview

This project implements a **Machine Learning Regression Model** to predict **sales of items at BigMart outlets**.

Unlike classification problems, this is a **Regression Task** because:

- 🎯 The target variable (**Item_Outlet_Sales**) is continuous.  
- 📊 The goal is to predict sales amounts for each product in each outlet.

The model uses **XGBoost Regressor**, a powerful gradient boosting algorithm suitable for regression tasks.

---

## 📊 Dataset Information

The dataset contains sales records from multiple BigMart outlets with features such as:

- 🏷️ **Item_Identifier** – Unique ID for each product  
- ⚖️ **Item_Weight** – Weight of the product  
- 🥛 **Item_Fat_Content** – Fat content category (Low Fat, Regular, etc.)  
- 🍫 **Item_Type** – Product category (Beverages, Snacks, etc.)  
- 💰 **Item_MRP** – Maximum Retail Price  
- 📏 **Item_Visibility** – % shelf space occupied by the product  
- 🏬 **Outlet_Identifier** – Unique ID for each outlet  
- 📦 **Outlet_Size** – Size of outlet (Small, Medium, High)  
- 🏙️ **Outlet_Location_Type** – City type (Tier 1, 2, 3)  
- 🛒 **Outlet_Type** – Type of outlet (Grocery Store, Supermarket, etc.)  
- 🗓️ **Outlet_Establishment_Year** – Year the outlet opened  

### 🎯 Target Variable
- **Item_Outlet_Sales** → Continuous numeric value representing item sales.

---

## ⚙️ Technologies & Libraries

- **Python 🐍**  
- **NumPy** (`numpy`) – Numerical operations  
- **Pandas** (`pandas`) – Data manipulation  
- **Seaborn** (`seaborn`) – Data visualization  
- **Matplotlib** (`matplotlib`) – Graph plotting  
- **Scikit-Learn** (`sklearn`) – Preprocessing, train-test split, metrics  
- **XGBoost** (`xgboost`) – Gradient boosting regressor  

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/SafaBelh/BigMart-sales-prediction
cd BigMart-Sales-Prediction
```

### 2️⃣ Install Dependencies

It is recommended to use a virtual environment.

```bash
pip install -r requirements.txt
```

Or manually install:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

### 3️⃣ Run the Project

```bash
python BigMartSalesPrediction.py
```

Or open the Jupyter Notebook in Google Colab.

---

## 📈 Model Performance

The model was evaluated using an 80/20 train-test split.

| Metric            | Training | Testing |
| :---------------- | :------: | :-----: |
| **R² Score**      |  0.8616  | 0.5445  |
| **RMSE**          |  639.85  | 1112.69 |

### 📌 Interpretation

- **Training R² = 0.8616** → Model explains ~86% of variance in training data.
- **Testing R² = 0.5445** → Model explains ~54% of variance on unseen data.
- **Training RMSE = 639.85** → Average prediction error on training data is ~640 units of sales.
- **Testing RMSE = 1112.69** → Average prediction error on test data is ~1113 units.

⚠️ *The gap between training and testing metrics indicates some overfitting. Future improvements could include reducing model complexity, feature selection, or trying other models.*

---

## 📊 Model Evaluation Visualizations

### 🔹 Predicted vs Actual Sales

This plot compares actual sales (blue) with predicted sales (red) for each test sample.

![Predicted vs Actual](images/predicted_vs_actual.png)

*Blue points represent actual sales, red points represent model predictions. Closer alignment indicates better performance.*

---

### 🔹 Feature Importance

The importance of each feature in predicting sales, showing which variables have the strongest influence on the model's predictions.

![Feature Importance](images/feature_importance.png)

*Higher values indicate greater influence on sales prediction. This helps identify key drivers of sales performance.*

---

## 🧠 Why XGBoost?

XGBoost was chosen because:

- ✔ Handles regression problems efficiently
- ✔ Captures complex relationships in data
- ✔ Resistant to overfitting with proper parameters
- ✔ Provides feature importance scores

---

## 🎓 Educational Concepts Covered

- Regression vs Classification
- Handling missing values intelligently
- Feature encoding and scaling
- Train-Test split
- Model evaluation with R² and RMSE
- Visualization of predictions and feature importance
- Pipeline creation for preprocessing and modeling

---

## 🔮 Future Improvements

- 🔍 Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- 📊 Explore other regression models (Random Forest, LightGBM)
- 🚀 Deploy as a web app using Streamlit or Flask
- 🤖 Automate retraining pipeline with new sales data

---

## 👩‍💻 Author

**Safa Belhouche**

© 2026 Safa Belhouche — All Rights Reserved