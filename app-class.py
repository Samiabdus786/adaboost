import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Customer Churn Prediction Dashboard")
st.markdown("Interactive AdaBoost Classification Dashboard")


DATA_PATH = "data/Churn_Modelling.csv"
MODEL_PATH = "models/adaboost_classifier.pkl"

FEATURE_COLUMNS = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
TARGET_COLUMN = "Exited"


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    return data[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()


@st.cache_resource
def train_or_load_model(X_train, y_train):
    os.makedirs("models", exist_ok=True)

    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            os.remove(MODEL_PATH)

    numeric_features = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]
    categorical_features = ["Geography", "Gender"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", AdaBoostClassifier(random_state=42)),
        ]
    )

    params = {
        "model__n_estimators": [50, 100, 150],
        "model__learning_rate": [0.01, 0.1, 1.0],
    }

    grid = GridSearchCV(
        pipeline,
        params,
        cv=5,
        scoring="f1",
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
    stratify=y,
)

model = train_or_load_model(X_train, y_train)

st.subheader("📂 Dataset Overview")

col1, col2 = st.columns([2, 1])

with col1:
    st.dataframe(data.head(), use_container_width=True)

with col2:
    st.info(f"Rows: {data.shape[0]}")
    st.info(f"Columns: {data.shape[1]}")
    st.info(f"Churn Rate: {data[TARGET_COLUMN].mean() * 100:.2f}%")

st.sidebar.header("⚙️ Dashboard Controls")
show_heatmap = st.sidebar.checkbox("Show Correlation Heatmap", value=True)
show_churn_chart = st.sidebar.checkbox("Show Churn Breakdown", value=True)

if show_heatmap:
    st.subheader("📊 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

if show_churn_chart:
    st.subheader("📈 Churn Breakdown")
    churn_counts = data[TARGET_COLUMN].map({0: "Stayed", 1: "Exited"}).value_counts().reset_index()
    churn_counts.columns = ["Status", "Customers"]
    fig = px.bar(
        churn_counts,
        x="Status",
        y="Customers",
        color="Status",
        title="Customer Churn Breakdown",
    )
    st.plotly_chart(fig, use_container_width=True)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

st.subheader("📌 Model Performance")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy:.4f}")
m2.metric("Precision", f"{precision:.4f}")
m3.metric("Recall", f"{recall:.4f}")
m4.metric("F1 Score", f"{f1:.4f}")

st.subheader("🧾 Classification Report")
report = classification_report(y_test, predictions, target_names=["Stayed", "Exited"], output_dict=True, zero_division=0)
st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.subheader("🔢 Confusion Matrix")
cm = confusion_matrix(y_test, predictions)
fig = px.imshow(
    cm,
    text_auto=True,
    labels=dict(x="Predicted", y="Actual", color="Customers"),
    x=["Stayed", "Exited"],
    y=["Stayed", "Exited"],
    title="Confusion Matrix",
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("🧠 Model Information")
st.success(
    """
Algorithm Used: AdaBoost Classifier

Preprocessing:
- Standard scaling for numeric columns
- One-hot encoding for Geography and Gender

Hyperparameter Tuning:
- GridSearchCV
- Cross Validation = 5
- Optimized Estimators
- Optimized Learning Rate
"""
)

st.subheader("👤 Customer Churn Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    credit_score = st.slider("Credit Score", 300, 900, 650)
    geography = st.selectbox("Geography", sorted(data["Geography"].unique()))
    gender = st.selectbox("Gender", sorted(data["Gender"].unique()))
    age = st.slider("Age", 18, 100, 40)

with col2:
    tenure = st.slider("Tenure", 0, 10, 5)
    balance = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
    products = st.slider("Number of Products", 1, 4, 1)

with col3:
    has_card = st.selectbox("Has Credit Card", [1, 0], format_func=lambda value: "Yes" if value else "No")
    is_active = st.selectbox("Is Active Member", [1, 0], format_func=lambda value: "Yes" if value else "No")
    salary = st.number_input("Estimated Salary", min_value=0.0, max_value=250000.0, value=100000.0, step=1000.0)

input_data = pd.DataFrame(
    [
        {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": has_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": salary,
        }
    ]
)

if st.button("Predict Churn"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📣 Prediction Result")
    if prediction == 1:
        st.error(f"This customer is likely to exit. Churn probability: {probability:.2%}")
    else:
        st.success(f"This customer is likely to stay. Churn probability: {probability:.2%}")

st.markdown("---")
st.markdown("Made with ❤️ using Streamlit and Scikit-Learn")
