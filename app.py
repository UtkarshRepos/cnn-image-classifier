# app.py
import streamlit as st
from PIL import Image
from src.predict import predict

# -----------------------------
# Streamlit App UI
# -----------------------------

st.set_page_config(
    page_title="CNN Image Classifier",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ CNN Image Classifier")
st.write("Upload an image and the CNN model will predict its class.")

# Image uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image
    image = Image.open(uploaded_file).convert("RGB")  # ensure 3 channels
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Make prediction
    with st.spinner("Predicting..."):
        prediction_idx = predict(image)
    
    # Map index to class label
    # Replace this list with your actual class names
    class_labels = ["Cat", "Dog", "Elephant", "Lion", "Tiger", "Horse", "Sheep", "Cow", "Bird", "Monkey"]
    
    if prediction_idx < len(class_labels):
        st.success(f"Prediction: **{class_labels[prediction_idx]}**")
    else:
        st.error(f"Prediction index out of range: {prediction_idx}")