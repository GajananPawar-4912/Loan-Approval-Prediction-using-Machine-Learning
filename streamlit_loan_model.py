import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import os

# Set page config
st.set_page_config(
    page_title="Loan Prediction App",
    page_icon="🏦",
    layout="wide"
)

# Title and description
st.title("🏦 Loan Status Prediction")
st.write("Predict loan approval status using Machine Learning")

# Load the saved model
@st.cache_resource
def load_model():
    try:
        # Use raw string or forward slashes for file path
        model_path = r"linear_regression_loan_model.pkl"
        with open(model_path, 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        return None

model = load_model()

if model is None:
    st.error("❌ Model file 'linear_regression_loan_model.pkl' not found!")
    st.info("Make sure the model file is in the same directory as this script.")
    st.stop()

st.success("✓ Model loaded successfully!")

# Display model info
st.sidebar.header("📋 Model Information")
st.sidebar.write(f"**Features Expected:** {model.n_features_in_}")
st.sidebar.write(f"**Intercept:** {model.intercept_:.4f}")

# Input section
st.sidebar.header("Enter Loan Details")

# Based on your model expecting 9 features
# Adjust feature names to match your actual training data
col1, col2 = st.columns(2)

with col1:
    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0,
        max_value=100000.0,
        value=5000.0,
        step=100.0
    )
    
    coapplicant_income = st.number_input(
        "Co-applicant Income",
        min_value=0.0,
        max_value=50000.0,
        value=0.0,
        step=100.0
    )
    
    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        max_value=500000.0,
        value=100000.0,
        step=10000.0
    )
    
    loan_amount_term = st.number_input(
        "Loan Amount Term (months)",
        min_value=12,
        max_value=480,
        value=360,
        step=12
    )

with col2:
    gender = st.selectbox(
        "Gender",
        options=["Male", "Female"],
        index=0
    )
    
    married = st.selectbox(
        "Married Status",
        options=["Yes", "No"],
        index=0
    )
    
    dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )
    
    education = st.selectbox(
        "Education",
        options=["Graduate", "Not Graduate"],
        index=0
    )
    
    employment = st.selectbox(
        "Employment Type",
        options=["Salaried", "Self Employed"],
        index=0
    )

# Prediction section
st.subheader("🔮 Make Prediction")

if st.button("Predict Loan Status", use_container_width=True):
    try:
        # Create feature array - EXACTLY 9 features
        # Adjust this based on your actual training features
        features = np.array([[
            applicant_income,
            coapplicant_income,
            loan_amount,
            loan_amount_term,
            1 if gender == "Male" else 0,           # Gender (1=Male, 0=Female)
            1 if married == "Yes" else 0,           # Married (1=Yes, 0=No)
            dependents,                              # Dependents
            1 if education == "Graduate" else 0,    # Education (1=Graduate, 0=Not)
            1 if employment == "Self Employed" else 0  # Employment (1=Self, 0=Salaried)
        ]])
        
        st.write(f"**Features sent to model:** {features.shape[1]} features")
        
        # Scale the features using MinMaxScaler
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Display results
        st.success("✅ Prediction Complete!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="Prediction Score",
                value=f"{prediction:.4f}",
                delta="Range: 0 (Reject) to 1 (Approve)"
            )
        
        with col2:
            if prediction > 0.5:
                st.success("🟢 **LIKELY TO BE APPROVED**", icon="✅")
            else:
                st.error("🔴 **LIKELY TO BE REJECTED**", icon="❌")
        
        # Display input summary
        st.write("---")
        st.subheader("📝 Input Summary")
        
        summary_df = pd.DataFrame({
            "Feature": [
                "Applicant Income",
                "Co-applicant Income",
                "Loan Amount",
                "Loan Term (months)",
                "Gender",
                "Married",
                "Dependents",
                "Education",
                "Employment"
            ],
            "Value": [
                f"₹{applicant_income:,.0f}",
                f"₹{coapplicant_income:,.0f}",
                f"₹{loan_amount:,.0f}",
                f"{loan_amount_term}",
                gender,
                married,
                dependents,
                education,
                employment
            ]
        })
        
        st.table(summary_df)
        
    except ValueError as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Make sure you have the correct number of features matching your trained model.")

# Footer
st.write("---")
st.info("💡 **Note:** This model is trained on historical loan data. Results are predictions only.")
st.caption("Model expects exactly 9 features for prediction.")