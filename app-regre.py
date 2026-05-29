import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib
import os

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import AdaBoostRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction Dashboard")
st.markdown("Interactive AdaBoost Regression Dashboard")

@st.cache_data
def load_data():
    return pd.read_csv("data/house_price.csv")

data = load_data()

selected_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "GarageArea",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt",
    "TotRmsAbvGrd",
    "SalePrice"
]

data = data[selected_columns]

os.makedirs("models", exist_ok=True)

MODEL_PATH = "models/adaboost_regressor.pkl"

X = data.drop("SalePrice", axis=1)
y = data["SalePrice"]

if not os.path.exists(MODEL_PATH):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    params = {
        "n_estimators": [50, 100, 150],
        "learning_rate": [0.01, 0.1, 1.0],
        "loss": ["linear", "square"]
    }

    grid = GridSearchCV(
        AdaBoostRegressor(random_state=42),
        params,
        cv=5,
        scoring="r2"
    )

    grid.fit(X_train, y_train)

    model = grid.best_estimator_

    joblib.dump(model, MODEL_PATH)

else:
    model = joblib.load(MODEL_PATH)

st.subheader("📂 Dataset Overview")

col1, col2 = st.columns([2,1])

with col1:
    st.dataframe(data.head())

with col2:
    st.info(f"Rows: {data.shape[0]}")
    st.info(f"Columns: {data.shape[1]}")

st.sidebar.header("⚙️ Dashboard Controls")

show_heatmap = st.sidebar.checkbox(
    "Show Correlation Heatmap",
    value=True
)

show_distribution = st.sidebar.checkbox(
    "Show House Price Distribution",
    value=True
)

if show_heatmap:

    st.subheader("📊 Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10,7))

    sns.heatmap(
        data.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

if show_distribution:

    st.subheader("📈 House Price Distribution")

    fig = px.histogram(
        data,
        x="SalePrice",
        nbins=30,
        title="House Price Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

predictions = model.predict(X)

mae = mean_absolute_error(y, predictions)
mse = mean_squared_error(y, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y, predictions)

st.subheader("📌 Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("MAE", f"{mae:.2f}")
m2.metric("MSE", f"{mse:.2f}")
m3.metric("RMSE", f"{rmse:.2f}")
m4.metric("R² Score", f"{r2:.4f}")

st.subheader("📉 Actual vs Predicted Prices")

comparison = pd.DataFrame({
    "Actual": y,
    "Predicted": predictions
})

fig = px.scatter(
    comparison,
    x="Actual",
    y="Predicted",
    title="Actual vs Predicted House Prices"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.subheader("⭐ Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Feature Importance"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.subheader("🧠 Model Information")

st.success("""
Algorithm Used: AdaBoost Regressor

Hyperparameter Tuning:
- GridSearchCV
- Cross Validation = 5
- Optimized Estimators
- Optimized Learning Rate
""")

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
    year_built = st.slider("Year Built", 1900, 2025, 2000)
    total_rooms = st.slider("Total Rooms Above Ground", 2, 15, 6)

input_data = pd.DataFrame([{
    "OverallQual": overall_qual,
    "GrLivArea": gr_liv_area,
    "GarageCars": garage_cars,
    "GarageArea": garage_area,
    "TotalBsmtSF": total_bsmt,
    "FullBath": full_bath,
    "YearBuilt": year_built,
    "TotRmsAbvGrd": total_rooms
}])

input_data = input_data.reindex(columns=X.columns, fill_value=0)

if st.button("Predict House Price"):

    prediction = model.predict(input_data)[0]

    st.subheader("💰 Predicted House Price")

    st.success(
        f"Estimated Price: ₹ {prediction:,.2f}"
    )

st.markdown("---")

st.markdown(
    "Made with ❤️ using Streamlit and Scikit-Learn"
)