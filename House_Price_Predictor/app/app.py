import streamlit as st
import pandas as pd
import joblib

st.title("House Price Predictor")

selected_model = st.selectbox(
    "Select Model",
    [
        "Linear",
        "Ridge",
        "Lasso"
    ]
)

if selected_model == "Linear":
    model = joblib.load(
        "models/linear_model.pkl"
    )

elif selected_model == "Ridge":
    model = joblib.load(
        "models/ridge_model.pkl"
    )

else:
    model = joblib.load(
        "models/lasso_model.pkl"
    )

area = st.number_input(
    "Area (sqft)",
    min_value=500
)

rooms = st.number_input(
    "Rooms",
    min_value=1
)

location_score = st.number_input(
    "Location Score",
    min_value=1,
    max_value=10
)

house_age = st.number_input(
    "House Age",
    min_value=0
)

parking = st.number_input(
    "Parking Spaces",
    min_value=0
)

if st.button("Predict"):

    input_data = pd.DataFrame(
        {
            "area": [area],
            "rooms": [rooms],
            "location_score": [location_score],
            "house_age": [house_age],
            "parking": [parking]
        }
    )

    prediction = model.predict(
        input_data
    )

    st.success(
        f"Predicted Price: ₹ {prediction[0]:,.0f}"
    )