import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Configuration and File Loading ---

# 1. Load the trained model and preprocessing objects
try:
    model = joblib.load('stacking_ensemble_model.joblib')
    scaler = joblib.load('scaler.joblib')
    imputer = joblib.load('imputer.joblib')
except FileNotFoundError:
    st.error("Error: Model or preprocessing files not found. Please ensure 'stacking_ensemble_model.joblib', 'scaler.joblib', and 'imputer.joblib' are in the same directory.")
    st.stop()

# 2. Feature names (must match the training features)
FEATURE_NAMES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
COLS_TO_IMPUTE = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']


# --- Prediction Function ---

def make_prediction(input_data):
    # 1. Convert input data to DataFrame (ensuring correct order and single row)
    input_df = pd.DataFrame([input_data], columns=FEATURE_NAMES)
    
    # 2. Apply Preprocessing (Crucial Step: Handles the 'missing zeros')
    # Replace 0s with NaN
    input_df[COLS_TO_IMPUTE] = input_df[COLS_TO_IMPUTE].replace(0, np.nan)
    
    # Apply Imputation (using the median fitted during training)
    input_imputed = imputer.transform(input_df)
    
    # Apply Scaling (using the Standard Scaler fitted during training)
    input_scaled = scaler.transform(input_imputed)
    
    # 3. Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1] # Probability of Outcome=1 (Diabetic)
    
    return prediction, probability


# --- Streamlit Interface ---

st.title("🩺 Diabetes Outcome Prediction using Ensemble ML")
st.markdown("### Advanced Stacking Ensemble Model Demo")

# Input Sliders and Numbers
with st.container():
    st.subheader("Patient Diagnostic Inputs")
    
    # Define ranges based on Pima Indians Dataset statistics
    
    col1, col2, col3 = st.columns(3)
    
    pregnancies = col1.number_input("1. Pregnancies", 0, 17, 1)
    glucose = col1.number_input("2. Glucose (mg/dL)", 0, 200, 120)
    blood_pressure = col2.number_input("3. Blood Pressure (mmHg)", 0, 122, 70)
    skin_thickness = col2.number_input("4. Skin Thickness (mm)", 0, 99, 20)
    insulin = col3.number_input("5. Insulin (mu U/ml)", 0, 846, 79)
    bmi = col3.number_input("6. BMI", 0.0, 67.1, 32.0, format="%.1f")
    
    # DPF and Age inputs
    dpf = st.slider("7. Diabetes Pedigree Function", 0.0, 2.42, 0.45, 0.01)
    age = st.slider("8. Age", 21, 81, 30)

# Combine inputs into a list
input_data = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]


# --- Prediction Button and Output ---

if st.button("Predict Diabetes Outcome"):
    
    # Run prediction
    prediction, probability = make_prediction(input_data)
    
    st.markdown("---")
    st.subheader("Prediction Result")

    # Display results based on prediction
    if prediction == 1:
        risk_level = "HIGH RISK"
        st.error(f"Prediction: DIABETIC ({risk_level})")
    else:
        risk_level = "LOW RISK"
        st.success(f"Prediction: NON-DIABETIC ({risk_level})")
        
    st.markdown(f"**Confidence (Probability of Diabetes):** **{probability:.2%}**")

    # Optional: Display the model's confidence visually
    st.progress(probability)
    
    # Display feature analysis note (for report justification)
    st.info("Note: Input values of 0 for Glucose, BP, Skin Thickness, Insulin, or BMI were handled as missing data using **Median Imputation** before prediction, demonstrating robust preprocessing.")


# --- Instructions to Run the App ---
st.sidebar.markdown("## How to Run This App")
st.sidebar.markdown("""
1. Save this file as `app.py`.
2. Ensure your model files (`*.joblib`) are in the same directory.
3. Open your terminal in the project directory.
4. Run the command: `streamlit run app.py`
""")