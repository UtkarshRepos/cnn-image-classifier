import streamlit as st
from predict import predict
from PIL import Image

st.title("CNN Image Classifier")

file = st.file_uploader("Upload Image")

if file:

    image = Image.open(file)
    st.image(image)

    result = predict(file)

    st.write("Prediction:", result)