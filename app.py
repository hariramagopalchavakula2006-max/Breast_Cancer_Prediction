import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("breast_cancer_model_10features.pkl")
scaler = joblib.load("scaler_10features.pkl")

# Page settings
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# Title
st.title("🩺 Breast Cancer Prediction")

st.write(
    "Enter the 10 most important tumor features "
    "to predict whether the tumor is Benign or Malignant."
)

st.subheader("Important Features")

# Create 3 columns
col1, col2, col3 = st.columns(3)

# Column 1
with col1:

    texture_worst = st.number_input(
        "Texture Worst",
        value=25.68
    )

    radius_se = st.number_input(
        "Radius SE",
        value=0.40517
    )

    symmetry_worst = st.number_input(
        "Symmetry Worst",
        value=0.29008
    )

    concave_points_mean = st.number_input(
        "Concave Points Mean",
        value=0.04892
    )


# Column 2
with col2:

    concavity_worst = st.number_input(
        "Concavity Worst",
        value=0.27219
    )

    area_se = st.number_input(
        "Area SE",
        value=40.33708
    )

    radius_worst = st.number_input(
        "Radius Worst",
        value=16.27
    )


# Column 3
with col3:

    area_worst = st.number_input(
        "Area Worst",
        value=880.58
    )

    concavity_mean = st.number_input(
        "Concavity Mean",
        value=0.08880
    )

    concave_points_worst = st.number_input(
        "Concave Points Worst",
        value=0.11461
    )


# Predict button
if st.button("🔍 Predict", use_container_width=True):

    # Create dataframe
    data = pd.DataFrame({
        "texture_worst": [texture_worst],
        "radius_se": [radius_se],
        "symmetry_worst": [symmetry_worst],
        "concave points_mean": [concave_points_mean],
        "concavity_worst": [concavity_worst],
        "area_se": [area_se],
        "radius_worst": [radius_worst],
        "area_worst": [area_worst],
        "concavity_mean": [concavity_mean],
        "concave points_worst": [concave_points_worst]
    })

    # Scale input
    data_scaled = scaler.transform(data)

    # Prediction
    prediction = model.predict(data_scaled)[0]

    # Probability
    probability = model.predict_proba(data_scaled)[0]

    benign_probability = probability[0] * 100
    malignant_probability = probability[1] * 100

    st.subheader("Prediction Result")

    if prediction == 0:

        st.success("🟢 Benign")

        st.write(
            "The model predicts the tumor as "
            "**Benign (Non-Cancerous)**."
        )

    else:

        st.error("🔴 Malignant")

        st.write(
            "The model predicts the tumor as "
            "**Malignant (Cancerous)**."
        )

    # Probability columns
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Benign Probability",
            f"{benign_probability:.2f}%"
        )

    with col2:
        st.metric(
            "Malignant Probability",
            f"{malignant_probability:.2f}%"
        )

    st.progress(
        float(malignant_probability / 100)
    )

    st.warning(
        "⚠️ This application is for educational/demo purposes only "
        "and must not be used as a medical diagnosis. "
        "Consult a qualified healthcare professional for clinical evaluation."
    )

st.caption(
    "Breast Cancer Prediction | Logistic Regression + StandardScaler"
)