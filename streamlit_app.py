import streamlit as st
from PIL import Image
import torch
import torch.nn.functional as F
import os
from model_loader import CNNModel  # Make sure your CNN model class is defined here
from utils import preprocess_image  # Preprocessing function

# --------------------------
# Streamlit Page Config
# --------------------------
st.set_page_config(
    page_title="NeuVision AI - CNN Image Classifier",
    page_icon="🚀",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; color: #ffffff; }
    .stButton>button { background-color: #6366F1; color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------
# Load Model
# --------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = os.path.join("model", "cnn_model.pth")
    model = CNNModel()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

model = load_model()

# --------------------------
# Title
# --------------------------
st.title("🚀 NeuVision AI - CNN Image Classification")
st.write(
    "Upload an image and let the CNN model predict its class. "
    "Built with PyTorch and Streamlit."
)

# --------------------------
# Image Upload
# --------------------------
uploaded_file = st.file_uploader("Choose an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    input_tensor = preprocess_image(image)  # returns torch tensor with batch dimension
    with st.spinner("Predicting..."):
        with torch.no_grad():
            output = model(input_tensor)
            probs = F.softmax(output, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()
            pred_prob = probs[0, pred_class].item()

    st.success(f"**Predicted Class:** {pred_class}")
    st.info(f"**Confidence:** {pred_prob*100:.2f}%")

# --------------------------
# Footer / Credits
# --------------------------
st.markdown("---")
st.markdown(
    "<center>NeuVision AI - CNN Image Classifier | Built with Streamlit & PyTorch 🚀</center>",
    unsafe_allow_html=True,
)