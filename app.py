
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("bike_sharing_model_compressed.pkl")

st.title("Bike-Sharing Demand Prediction")
st.write("Predict the number of bike rentals using Machine Learning.")

st.header("Enter Bike Rental Details")

season = st.selectbox("Season", [1, 2, 3, 4])
year = st.selectbox("Year", [0, 1])
month = st.slider("Month", 1, 12, 6)
hour = st.slider("Hour", 0, 23, 17)
holiday = st.selectbox("Holiday", [0, 1])
weekday = st.slider("Weekday", 0, 6, 3)
workingday = st.selectbox("Working Day", [0, 1])
weather = st.selectbox("Weather Situation", [1, 2, 3, 4])
temp = st.slider("Temperature (normalized)", 0.0, 1.0, 0.6)
atemp = st.slider("Feeling Temperature (normalized)", 0.0, 1.0, 0.6)
hum = st.slider("Humidity (normalized)", 0.0, 1.0, 0.5)
windspeed = st.slider("Windspeed (normalized)", 0.0, 1.0, 0.2)

if st.button("Predict Bike Rentals"):

    input_data = pd.DataFrame({
        'season': [season],
        'yr': [year],
        'mnth': [month],
        'hr': [hour],
        'holiday': [holiday],
        'weekday': [weekday],
        'workingday': [workingday],
        'weathersit': [weather],
        'temp': [temp],
        'atemp': [atemp],
        'hum': [hum],
        'windspeed': [windspeed]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Bike Rentals: {round(prediction[0])}"
    )
