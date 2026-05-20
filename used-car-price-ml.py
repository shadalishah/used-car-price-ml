import pandas as pd
import os

# Get the current working directory
cwd = os.getcwd()
print(f"Current working directory: {cwd}")

# Load the CSV file
csv_file = "car data.csv"
df = pd.read_csv(csv_file)

# Display information about the dataset
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

print(f"\nColumn names and types:")
print(df.dtypes)

print(f"\nDataset info:")
print(df.info())

"""
data_preprocessing.py

Clean + transform car dataset
Author: Shad Ali Shah
"""

import pandas as pd


def drop_high_missing_columns(df, threshold=0.3):
    """Drop columns with >30% missing values."""
    missing_ratio = df.isnull().mean()
    cols_to_keep = missing_ratio[missing_ratio <= threshold].index
    return df[cols_to_keep]


def clean_data(df):
    """Basic cleaning."""
    
    # Drop useless column
    df = df.drop(columns=["Car_Name"], errors="ignore")
    
    # Apply missing threshold
    df = drop_high_missing_columns(df, threshold=0.3)
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Fix numeric columns
    num_cols = ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
    
    # Drop invalid rows
    df = df.dropna()
    
    return df


def transform_data(df):
    """Handle categorical variables (Encoding)."""
    
    # One-hot encoding (best for low-cardinality features)
    df = pd.get_dummies(
        df,
        columns=["Fuel_Type", "Selling_type", "Transmission"],
        drop_first=True  # avoid dummy trap
    )
    
    return df


# ---------- Run ----------
if __name__ == "__main__":
    df = pd.read_csv("car data.csv")

    print("[Before]", df.shape)

    df = clean_data(df)
    df = transform_data(df)

    print("[After]", df.shape)

    df.to_csv("car_processed.csv", index=False)

    print("✅ Processed dataset saved as 'car_processed.csv'")

"""
eda_car_price.py

Essential EDA for car price dataset
Author: Shad Ali Shah
"""

import pandas as pd
import plotly.express as px
import plotly.io as pio

pio.renderers.default = "browser"


def load_data():
    return pd.read_csv("car_clean.csv")


# ---------- Correlation ----------
def plot_correlation(df):
    corr = df.corr(numeric_only=True)

    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap"
    )

    fig.write_image("correlation.png", scale=2)
    fig.show()


# ---------- Scatter ----------
def plot_scatter(df):
    features = ["Year", "Present_Price", "Driven_kms"]

    for col in features:
        fig = px.scatter(
            df,
            x=col,
            y="Selling_Price",
            trendline="ols",
            title=f"{col} vs Selling Price"
        )

        fig.write_image(f"{col}_vs_price.png", scale=2)
        fig.show()


# ---------- Categorical Impact ----------
def plot_categorical(df):
    cats = ["Fuel_Type", "Selling_type", "Transmission"]

    for col in cats:
        fig = px.box(
            df,
            x=col,
            y="Selling_Price",
            title=f"{col} vs Price"
        )

        fig.write_image(f"{col}_vs_price.png", scale=2)
        fig.show()


# ---------- Distribution ----------
def plot_distribution(df):
    cols = ["Selling_Price", "Present_Price", "Driven_kms"]

    for col in cols:
        fig = px.histogram(
            df,
            x=col,
            nbins=30,
            title=f"{col} Distribution"
        )

        fig.write_image(f"{col}_dist.png", scale=2)
        fig.show()


# ---------- Main ----------
def main():
    df = load_data()

    plot_correlation(df)
    plot_scatter(df)
    plot_categorical(df)
    plot_distribution(df)


if __name__ == "__main__":
    main()

"""
eda_car_price_beautiful.py

Styled + Professional EDA Visualization
Author: Shad Ali Shah
"""

import pandas as pd
import plotly.express as px
import plotly.io as pio

pio.renderers.default = "browser"


# ---------- Global Styling ----------
def style(fig):
    fig.update_layout(
        template="plotly_dark",
        font=dict(size=16, family="Arial"),
        title=dict(font=dict(size=24)),
        width=950,
        height=600
    )
    return fig


# ---------- Load ----------
df = pd.read_csv("car_processed.csv")
df_raw = pd.read_csv("car data.csv")

print("[INFO] Dataset shape:", df.shape)


# ---------- 1. Correlation Heatmap ----------
fig = px.imshow(
    df.corr(),
    text_auto=True,
    color_continuous_scale="RdBu_r",
    title="Feature Correlation Heatmap"
)

fig = style(fig)
fig.write_image("correlation.png", scale=3)
fig.show()


# ---------- 2. Scatter (Core Relationships) ----------
colors = ["#00FFAA", "#FF6F61", "#FFA500"]

for col, color in zip(["Present_Price", "Year", "Driven_kms"], colors):
    fig = px.scatter(
        df,
        x=col,
        y="Selling_Price",
        trendline="ols",
        color_discrete_sequence=[color],
        title=f"{col} vs Selling Price"
    )
    
    fig = style(fig)
    fig.write_image(f"{col}_vs_price.png", scale=3)
    fig.show()


# ---------- 3. Distribution ----------
colors = ["#636EFA", "#EF553B", "#00CC96"]

for col, color in zip(["Selling_Price", "Present_Price", "Driven_kms"], colors):
    fig = px.histogram(
        df,
        x=col,
        nbins=30,
        color_discrete_sequence=[color],
        title=f"{col} Distribution"
    )
    
    fig = style(fig)
    fig.write_image(f"{col}_dist.png", scale=3)
    fig.show()


# ---------- 4. Categorical Impact (Important) ----------
colors = ["#AB63FA", "#19D3F3", "#FF6692"]

for col, color in zip(["Fuel_Type", "Selling_type", "Transmission"], colors):
    fig = px.box(
        df_raw,
        x=col,
        y="Selling_Price",
        color=col,
        color_discrete_sequence=[color],
        title=f"{col} Impact on Price"
    )
    
    fig = style(fig)
    fig.write_image(f"{col}_vs_price.png", scale=3)
    fig.show()


# ---------- DONE ----------
print("\n✅ Stylish EDA completed. All plots saved as high-quality PNG.")

"""
data_split.py

Train-test split for car price prediction
Author: Shad Ali Shah
"""

import pandas as pd
from sklearn.model_selection import train_test_split


# ---------- Load processed data ----------
df = pd.read_csv("car_processed.csv")


# ---------- Features & Target ----------
X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]


# ---------- Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ---------- Check ----------
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

"""
model_comparison.py

Compare 3 regression models on car price dataset
Author: Shad Ali Shah
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------- Load Data ----------
df = pd.read_csv("car_processed.csv")

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ---------- Evaluation Function ----------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    return mae, mse, rmse, r2


# ---------- Models ----------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}


# ---------- Train + Evaluate ----------
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    mae, mse, rmse, r2 = evaluate(y_test, preds)
    
    results.append([name, mae, mse, rmse, r2])


# ---------- Results Table ----------
results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "MSE", "RMSE", "R2"]
)

# ---------- Results Table ----------
results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "MSE", "RMSE", "R2"]
)


# ---------- Print Results ----------
print("\n=== Model Comparison ===")
print(results_df)


# ---------- Save Results ----------
results_df.to_csv("model_comparison_results.csv", index=False)
print("\n✅ Results saved as 'model_comparison_results.csv'")


# ---------- Best Model ----------
best_model = results_df.loc[results_df["R2"].idxmax(), "Model"]

print(f"\n🏆 Best Model: {best_model}")

"""
prediction_linear.py

Predict car price using Linear Regression
Author: Shad Ali Shah
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


# ---------- Load Data ----------
df = pd.read_csv("car_processed.csv")

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# ---------- Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- Train Model ----------
model = LinearRegression()
model.fit(X_train, y_train)


# ---------- Future Input (Example) ----------
# ⚠️ Values must match processed dataset columns
new_data = X.iloc[:1].copy()   # safe template (you can edit values)

# Example modification (optional)
new_data.iloc[0, 0] = 2018     # Year
new_data.iloc[0, 1] = 6.5      # Present_Price
new_data.iloc[0, 2] = 30000    # Driven_kms


# ---------- Predict ----------
prediction = model.predict(new_data)

print(f"✅ Predicted Car Price: {prediction[0]:.2f}")

# Add prediction to dataframe
new_data["Predicted_Price"] = prediction

# Save to CSV
new_data.to_csv("car_price_predictions.csv", index=False)

print("✅ Predictions saved as 'car_price_predictions.csv'")
