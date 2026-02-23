
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('risk_model.pkl')

st.title("Healthcare Risk Stratification App")

# User Inputs
age = st.number_input("Age", min_value=0)
length_of_stay = st.number_input("Length of Stay (days)", min_value=0)
treatment_cost = st.number_input("Treatment Cost", min_value=0.0)
abnormal_count = st.number_input("Abnormal Lab Count", min_value=0)

if st.button("Predict"):
    input_data = pd.DataFrame([[age, length_of_stay, treatment_cost, abnormal_count]],
                              columns=['Age', 'LengthOfStay', 'TreatmentCost', 'AbnormalLabCount'])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.write(f"Risk Prediction: {'High Risk' if prediction == 1 else 'Low Risk'}")
    st.write(f"Risk Probability: {round(probability, 2)}")