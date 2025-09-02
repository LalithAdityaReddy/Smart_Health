
import streamlit as st
import numpy as np
from PIL import Image
import joblib
import tensorflow as tf

# Load models
diabetes_model = joblib.load('diabetes_model.pkl')
scaler = joblib.load('scaler.pkl')
chest_model = tf.keras.models.load_model('chest_xray_model.h5')

# Streamlit Title
st.title("Health Insights Dashboard")

# Sidebar: Diabetes Prediction
st.sidebar.header("Diabetes Prediction")
age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=30)
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0)
glucose = st.sidebar.number_input("Glucose Level", min_value=50, max_value=250, value=120)

if st.sidebar.button("Predict Diabetes"):
    input_data = np.array([[age, bmi, glucose]])  # You can add other features
    input_scaled = scaler.transform(input_data)
    prediction = diabetes_model.predict(input_scaled)
    st.write("Diabetes Prediction:", "Positive" if prediction[0]==1 else "Negative")

# Sidebar: Chest X-ray Prediction
st.sidebar.header("Chest X-ray Prediction")
uploaded_file = st.sidebar.file_uploader("Upload X-ray Image", type=["jpg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).resize((224,224))
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    img_array = np.array(image)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = chest_model.predict(img_array)
    st.write("Chest X-ray Prediction:", "Pneumonia" if pred[0][0]>0.5 else "Normal")
