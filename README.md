# 🚗 Used Car Price Predictor

> End-to-end ML pipeline for used car price prediction — EDA, preprocessing, and model comparison using Scikit-learn.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Plotly](https://img.shields.io/badge/Plotly-Visualization-purple?logo=plotly)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Project Overview

This project builds a complete machine learning pipeline to predict the **selling price of used cars** based on features such as manufacture year, present market price, kilometers driven, fuel type, transmission type, and seller type.

The pipeline covers data cleaning, feature engineering, exploratory data analysis (EDA), model training, and performance evaluation across three regression models.

---

## 📁 Project Structure

```
used-car-price-ml/
│
├── car data.csv                  # Raw dataset
├── car_processed.csv             # Cleaned & encoded dataset
├── car_price_predictions.csv     # Sample predictions output
├── model_comparison_results.csv  # Model evaluation metrics
│
├── load_data.py                  # Data loading & inspection
├── data_preprocessing.py         # Cleaning + one-hot encoding
├── eda_car_price.py              # Core EDA visualizations
├── eda_car_price_beautiful.py    # Styled, publication-ready EDA
├── data_split.py                 # Train/test split
├── model_comparison.py           # Train & compare 3 models
├── prediction_linear.py          # Inference with best model
│
└── plots/                        # All generated charts (PNG)
    ├── correlation.png
    ├── Selling_Price_dist.png
    ├── Present_Price_dist.png
    ├── Driven_kms_dist.png
    ├── Present_Price_vs_price.png
    ├── Year_vs_price.png
    ├── Driven_kms_vs_price.png
    ├── Fuel_Type_vs_price.png
    ├── Selling_type_vs_price.png
    └── Transmission_vs_price.png
```

---

## 🔍 Dataset

| Feature | Type | Description |
|---|---|---|
| `Year` | Numeric | Year of manufacture |
| `Selling_Price` | Numeric (Target) | Price the car was sold at (Lakhs INR) |
| `Present_Price` | Numeric | Current showroom price |
| `Driven_kms` | Numeric | Total kilometers driven |
| `Fuel_Type` | Categorical | Petrol / Diesel / CNG |
| `Selling_type` | Categorical | Dealer / Individual |
| `Transmission` | Categorical | Manual / Automatic |
| `Owner` | Numeric | Number of previous owners |

---

## ⚙️ Pipeline Steps

### 1. Data Preprocessing (`data_preprocessing.py`)
- Dropped irrelevant column (`Car_Name`)
- Removed duplicates and rows with missing values
- Coerced numeric columns with `pd.to_numeric`
- Applied **one-hot encoding** with `drop_first=True` to avoid multicollinearity

### 2. Exploratory Data Analysis
- **Correlation heatmap** — `Present_Price` has the strongest correlation with `Selling_Price` (r = 0.88)
- **Distribution plots** — all price/km variables are right-skewed
- **Scatter plots** — `Present_Price` shows near-linear relationship with selling price
- **Box plots** — Diesel cars and Automatic transmission command significantly higher prices

### 3. Model Training & Comparison (`model_comparison.py`)

Three regression models trained on an 80/20 train-test split (`random_state=42`):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** | **1.47** | **2.52** | **0.753** ✅ |
| Gradient Boosting | 1.21 | 2.76 | 0.704 |
| Random Forest | 1.49 | 3.58 | 0.502 |

> **Best Model: Linear Regression** (highest R² on test set)

---

## 📊 Key Visualizations

| Chart | Insight |
|---|---|
| Correlation Heatmap | `Present_Price` ↔ `Selling_Price` = 0.88 |
| Present Price vs Selling Price | Near-linear, strong positive trend |
| Fuel Type vs Price | Diesel cars sell at 2–3× petrol car prices |
| Transmission vs Price | Automatic cars have wider price range & higher median |
| Selling Type vs Price | Dealer listings are priced significantly higher than individual sellers |
| Driven kms Distribution | Heavy right skew — majority under 100k km |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas scikit-learn plotly kaleido numpy
```

### Run the Pipeline
```bash
# Step 1: Preprocess
python data_preprocessing.py

# Step 2: EDA
python eda_car_price_beautiful.py

# Step 3: Train & compare models
python model_comparison.py

# Step 4: Predict
python prediction_linear.py
```

---

## 📈 Results Summary

- Linear Regression achieves **R² = 0.753**, explaining 75% of variance in used car prices
- `Present_Price` is by far the most informative feature
- Diesel fuel type and automatic transmission are strong positive price predictors
- Individual sellers consistently price lower than dealers

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Pandas** — data manipulation
- **Scikit-learn** — modeling & evaluation
- **Plotly** — interactive & styled visualizations
- **NumPy** — numerical operations

---

## 👤 Author

**Shad Ali Shah**  
MPhil Economics | Machine Learning & Data Analytics  
[Portfolio](https://shad-ali-canvas.lovable.app/#top)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
