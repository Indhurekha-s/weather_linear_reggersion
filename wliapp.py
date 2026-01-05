import streamlit as st
import pandas as pd
import joblib

# Load model & scaler
model = joblib.load("daily_temperature_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(
    page_title="Temperature Predictor",
    page_icon="🌡️",
    layout="centered"
)
st.title("🌡️ Daily Temperature Prediction")
st.markdown("Predict temperature using sunlight hours & humidity level")

# -------- INPUT FORM -------- #
with st.form("temp_form"):

    hours_sunlight = st.slider(
        "☀️ Hours of Sunlight",
        0.0, 24.0, 6.0
    )

    humidity_level = st.slider(
        "💧 Humidity Level (%)",
        0.0, 100.0, 60.0
    )

    submit = st.form_submit_button("Predict Temperature")

# -------- PREDICTION -------- #
if submit:
    input_df = pd.DataFrame([{
        "hours_sunlight": hours_sunlight,
        "humidity_level": humidity_level
    }])

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    st.success(f"🌡️ Predicted Daily Temperature: **{prediction:.2f} °C**")
