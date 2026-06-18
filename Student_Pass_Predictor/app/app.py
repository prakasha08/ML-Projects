import streamlit as st
import joblib

model = joblib.load(
    "models/student_model.pkl"
)

st.title(
    "Student Pass Predictor"
)

study_hours = st.number_input(
    "Study Hours"
)

attendance = st.number_input(
    "Attendance"
)

assignment_score = st.number_input(
    "Assignment Score"
)

if st.button("Predict"):

    import pandas as pd

    input_data = pd.DataFrame(
        {
            "study_hours": [study_hours],
            "attendance": [attendance],
            "assignment_score": [assignment_score]
        }
    )

    result = model.predict(input_data)

    if result[0] == 1:
        st.success("PASS")
    else:
        st.error("FAIL")