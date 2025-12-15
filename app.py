import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
import os

st.title("Energy Efficiency Prediction App")
st.write("Predict Heating Load using building parameters")

# --- Load Model ---
MODEL_PATH = "neural_network_model.keras"
SCALER_PATH = "scaler.pkl"

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at {MODEL_PATH}")
    st.stop()

if not os.path.exists(SCALER_PATH):
    st.error(f"Scaler file not found at {SCALER_PATH}")
    st.stop()

try:
    # Keras 3 safe load with compile=False
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

try:
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    st.error(f"Error loading scaler: {e}")
    st.stop()

# --- User Inputs ---
relative_compactness = st.number_input("Relative Compactness", 0.6, 1.0, 0.8)
surface_area = st.number_input("Surface Area", 400.0, 900.0, 500.0)
wall_area = st.number_input("Wall Area", 200.0, 400.0, 300.0)
roof_area = st.number_input("Roof Area", 100.0, 200.0, 110.0)
overall_height = st.number_input("Overall Height", 3.5, 7.0, 7.0)
orientation = st.selectbox("Orientation", [2, 3, 4, 5])
glazing_area = st.slider("Glazing Area", 0.0, 0.4, 0.2)
glazing_dist = st.selectbox("Glazing Area Distribution", [0, 1, 2, 3, 4, 5])

input_data = np.array([[relative_compactness, surface_area, wall_area,
                        roof_area, overall_height, orientation,
                        glazing_area, glazing_dist]])

# --- Scale Input ---
try:
    input_scaled = scaler.transform(input_data)
except Exception as e:
    st.error(f"Error scaling input: {e}")
    st.stop()

# --- Prediction ---
if st.button("Predict Heating Load"):
    try:
        prediction = model.predict(input_scaled)
        st.success(f"Predicted Heating Load: {prediction[0][0]:.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
