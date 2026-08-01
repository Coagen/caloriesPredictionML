import streamlit as st
import joblib
from pathlib import Path

# ============================
# Load Model & Metrics
# ============================

BASE_DIR = Path(__file__).resolve().parent.parent

model = joblib.load(BASE_DIR / "model" / "lr_calories.pkl")
metrics = joblib.load(BASE_DIR / "model" / "metrics.pkl")

# ============================
# Page
# ============================

st.set_page_config(
    page_title="Calories Burn Prediction",
    page_icon="🔥",
    layout="centered"
)

st.title("🔥 Calories Burn Prediction")

st.write(
    "Enter the details below to estimate the number of calories burned."
)

# ============================
# User Inputs
# ============================

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

gender_value = 0 if gender == "Male" else 1

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=25
)

height = st.number_input(
    "Height (cm)",
    min_value=100.0,
    max_value=250.0,
    value=170.0
)

weight = st.number_input(
    "Weight (kg)",
    min_value=20.0,
    max_value=250.0,
    value=70.0
)

duration = st.number_input(
    "Exercise Duration (minutes)",
    min_value=1.0,
    value=30.0
)

heart_rate = st.number_input(
    "Heart Rate",
    min_value=40.0,
    max_value=220.0,
    value=100.0
)

body_temp = st.number_input(
    "Body Temperature (°C)",
    min_value=35.0,
    max_value=45.0,
    value=37.0
)

# ============================
# Prediction
# ============================

if st.button("Predict Calories Burned"):

    input_data = [[
        gender_value,
        age,
        height,
        weight,
        duration,
        heart_rate,
        body_temp
    ]]

    prediction = model.predict(input_data)

    st.success(
        f"Estimated Calories Burned: **{prediction[0]:.2f} Calories**"
    )

    st.divider()

    st.subheader("📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "R² Score",
        f"{metrics['r2_score']*100:.2f}%"
    )

    col2.metric(
        "MAE",
        f"{metrics['mae']:.2f}"
    )

    col3.metric(
        "RMSE",
        f"{metrics['rmse']:.2f}"
    )