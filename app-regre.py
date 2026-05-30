import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split


st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 House Price Prediction Dashboard")
st.markdown("Interactive AdaBoost Regression Dashboard")


DATA_PATH = "data/AmesHousing.csv"
MODEL_PATH = "models/adaboost_regressor.pkl"

FEATURE_COLUMNS = [
    "Overall Qual",
    "Gr Liv Area",
    "Garage Cars",
    "Garage Area",
    "Total Bsmt SF",
    "Full Bath",
    "Year Built",
    "TotRms AbvGrd",
]
TARGET_COLUMN = "SalePrice"


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    selected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    data = data[selected_columns].dropna()
    return data


@st.cache_resource
def train_or_load_model(X_train, y_train):
    os.makedirs("models", exist_ok=True)

    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            os.remove(MODEL_PATH)

    params = {
        "n_estimators": [50, 100, 150],
        "learning_rate": [0.01, 0.1, 1.0],
        "loss": ["linear", "square"],
    }

    grid = GridSearchCV(
        AdaBoostRegressor(random_state=42),
        params,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    joblib.dump(model, MODEL_PATH)
    return model


data = load_data()

X = data[FEATURE_COLUMNS]
y = data[TARGET_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = train_or_load_model(X_train, y_train)

st.subheader("📂 Dataset Overview")

col1, col2 = st.columns([2, 1])

with col1:
    st.dataframe(data.head(), use_container_width=True)

with col2:
    st.info(f"Rows: {data.shape[0]}")
    st.info(f"Columns: {data.shape[1]}")

st.sidebar.header("⚙️ Dashboard Controls")

show_heatmap = st.sidebar.checkbox("Show Correlation Heatmap", value=True)
show_distribution = st.sidebar.checkbox("Show House Price Distribution", value=True)

if show_heatmap:
    st.subheader("📊 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

if show_distribution:
    st.subheader("📈 House Price Distribution")
    fig = px.histogram(
        data,
        x=TARGET_COLUMN,
        nbins=30,
        title="House Price Distribution",
    )
    st.plotly_chart(fig, use_container_width=True)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

st.subheader("📌 Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("MAE", f"{mae:,.2f}")
m2.metric("MSE", f"{mse:,.2f}")
m3.metric("RMSE", f"{rmse:,.2f}")
m4.metric("R² Score", f"{r2:.4f}")

st.subheader("📉 Actual vs Predicted Prices")

comparison = pd.DataFrame(
    {
        "Actual": y_test,
        "Predicted": predictions,
    }
)

fig = px.scatter(
    comparison,
    x="Actual",
    y="Predicted",
    title="Actual vs Predicted House Prices",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("⭐ Feature Importance")

importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
).sort_values(by="Importance", ascending=False)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Feature Importance",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("🧠 Model Information")

st.success(
    """
Algorithm Used: AdaBoost Regressor

Hyperparameter Tuning:
- GridSearchCV
- Cross Validation = 5
- Optimized Estimators
- Optimized Learning Rate
"""
)

st.subheader("🏡 House Price Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    overall_qual = st.slider("Overall Quality", 1, 10, 5)
    gr_liv_area = st.slider("Ground Living Area", 300, 5000, 1500)
    garage_cars = st.slider("Garage Cars", 0, 5, 2)

with col2:
    garage_area = st.slider("Garage Area", 0, 1500, 500)
    total_bsmt = st.slider("Total Basement Area", 0, 3000, 800)
    full_bath = st.slider("Full Bathrooms", 0, 5, 2)

with col3:
    year_built = st.slider("Year Built", 1870, 2026, 2000)
    total_rooms = st.slider("Total Rooms Above Ground", 2, 15, 6)

input_data = pd.DataFrame(
    [
        {
            "Overall Qual": overall_qual,
            "Gr Liv Area": gr_liv_area,
            "Garage Cars": garage_cars,
            "Garage Area": garage_area,
            "Total Bsmt SF": total_bsmt,
            "Full Bath": full_bath,
            "Year Built": year_built,
            "TotRms AbvGrd": total_rooms,
        }
    ]
)

if st.button("Predict House Price"):
    prediction = model.predict(input_data)[0]
    st.subheader("💰 Predicted House Price")
    st.success(f"Estimated Price: ${prediction:,.2f}")

st.markdown("---")
st.markdown("Made with ❤️ using Streamlit and Scikit-Learn")
