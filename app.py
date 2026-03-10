import streamlit as st
from src.predict import predict
from PIL import Image

st.title("CNN Image Classifier")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    result = predict(image)
    st.write(f"Prediction: {result}")