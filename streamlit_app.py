import streamlit as st
import time
import pandas as pd
import plotly.express as px
from PIL import Image
from model_loader import load_model
from utils import get_prediction

st.set_page_config(
    page_title="NeuVision AI | Image Recognition",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Theme and Glassmorphism CSS
st.markdown("""
<style>
    /* Main Background with animated gradient */
    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .stApp {
        background: linear-gradient(-45deg, #091a28, #16222A, #3A6073, #1e3c72);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        background-attachment: fixed;
    }
    
    /* Neon Text and Shadows */
    h1, h2, h3, h4, p, span, label {
        color: #e0e0e0 !important;
    }
    .main-title {
        font-size: 4rem;
        font-weight: 900;
        background: -webkit-linear-gradient(45deg, #00f2fe, #4facfe, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0px 0px 30px rgba(79, 172, 254, 0.6);
        margin-bottom: 0;
        text-align: center;
        letter-spacing: 2px;
    }
    
    .subtitle {
        text-align: center;
        font-size: 1.3rem;
        color: #b0c4de !important;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 1px;
    }

    /* Glassmorphism Containers */
    .glass-container {
        background: rgba(20, 30, 48, 0.4);
        border-radius: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 2.5rem;
        margin: 1.5rem 0;
        transition: all 0.4s ease;
    }
    .glass-container:hover {
        transform: translateY(-8px);
        box-shadow: 0 15px 45px rgba(0, 242, 254, 0.15);
        border: 1px solid rgba(0, 242, 254, 0.3);
    }
    
    /* Hide Default Streamlit Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: transparent !important;}
    
    /* Upload Box Styling */
    .stFileUploader > div > div {
        background: rgba(0, 0, 0, 0.2) !important;
        border: 2px dashed rgba(0, 242, 254, 0.4) !important;
        border-radius: 20px !important;
        transition: all 0.3s ease;
    }
    .stFileUploader > div > div:hover {
        border-color: #00f2fe !important;
        background: rgba(0, 242, 254, 0.05) !important;
        box-shadow: 0 0 15px rgba(0, 242, 254, 0.2);
    }

    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00c6ff 0%, #0072ff 100%);
        color: white !important;
        border: none;
        padding: 12px 28px;
        border-radius: 50px;
        font-weight: bold;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 114, 255, 0.4);
        width: 100%;
    }
    .stButton>button:hover {
        transform: scale(1.03);
        box-shadow: 0 6px 25px rgba(0, 114, 255, 0.6);
    }
    
    /* Model Architecture Section */
    .arch-text {
        font-family: 'Courier New', monospace;
        color: #00f2fe !important;
        background: rgba(0, 0, 0, 0.6);
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #00c6ff;
        font-size: 0.95rem;
        line-height: 1.6;
        box-shadow: inset 0 0 20px rgba(0,0,0,0.5);
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        white-space: pre-wrap;
        background-color: rgba(255, 255, 255, 0.03);
        border-radius: 10px 10px 0 0;
        gap: 10px;
        padding-top: 10px;
        padding-bottom: 10px;
        padding-left: 20px;
        padding-right: 20px;
        color: #aaa;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 242, 254, 0.1);
        border-bottom: 3px solid #00f2fe;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# Main Header
st.markdown("<h1 class='main-title'>NeuVision AI</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Interactive Convolutional Neural Network Engine</div>", unsafe_allow_html=True)

# Load Model
try:
    with st.spinner("Initializing Deep Learning Engine..."):
        model = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# Interactive Tabs
tab1, tab2, tab3 = st.tabs(["🚀 Live Inference", "🧠 Neural Architecture", "📊 Model Insights"])

with tab1:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("<div class='glass-container'>", unsafe_allow_html=True)
        st.markdown("### 📥 Neural Input Source")
        st.markdown("<p style='color:#ccc !important;'>Upload a high-resolution image to begin feature extraction.</p>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])
        
        image = None
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Verified Image Source", use_column_width=True)
            except Exception as e:
                st.error("Corrupted or unsupported format detected.")
                uploaded_file = None
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='glass-container'>", unsafe_allow_html=True)
        st.markdown("### 🔬 Inference Output")
        
        if uploaded_file is not None and image is not None:
            if st.button("Initialize Forward Pass"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                status_text.markdown("<i>Allocating tensors...</i>", unsafe_allow_html=True)
                
                # Visual Loading Animation
                time.sleep(0.3)
                progress_bar.progress(25)
                status_text.markdown("<i>Computing feature maps (Conv2d, ReLU)...</i>", unsafe_allow_html=True)
                
                time.sleep(0.4)
                progress_bar.progress(60)
                status_text.markdown("<i>Downsampling via MaxPool2d...</i>", unsafe_allow_html=True)
                
                time.sleep(0.3)
                progress_bar.progress(85)
                status_text.markdown("<i>Activating dense layers...</i>", unsafe_allow_html=True)
                
                # Inference execution
                pred_class, conf, top5 = get_prediction(model, image)
                
                progress_bar.progress(100)
                status_text.markdown("<strong style='color:#00f2fe;'>Classification Complete</strong>", unsafe_allow_html=True)
                
                st.markdown(f"""
                <div style='text-align: center; margin-top: 30px; margin-bottom: 30px; background: rgba(0, 242, 254, 0.05); padding: 30px; border-radius: 20px; border: 1px solid rgba(0, 242, 254, 0.3); box-shadow: 0 0 30px rgba(0, 242, 254, 0.1);'>
                    <h2 style='margin:0; font-size: 3rem; color: #00f2fe !important; text-transform: uppercase; letter-spacing: 2px;'>{pred_class}</h2>
                    <p style='margin:10px 0 0 0; font-size: 1.4rem; color: #fff !important;'>Confidence Matrix: <span style='color:#00f2fe; font-weight:bold;'>{conf:.2f}%</span></p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("#### Probability Distribution Vector")
                df = pd.DataFrame(top5)
                fig = px.bar(df, x="confidence", y="class", orientation='h',
                             color="confidence", color_continuous_scale="blues",
                             labels={"confidence":"Probability (%)", "class": "Categorical Class"})
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="white",
                    margin=dict(l=0, r=0, t=10, b=0),
                    height=250,
                    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.1)'),
                    yaxis=dict(showgrid=False)
                )
                fig.update_coloraxes(showscale=False)
                fig.update_yaxes(autorange="reversed")
                st.plotly_chart(fig, use_container_width=True)
                
        else:
            st.info("System is ready. Awaiting visual input payload.")
            # Show a placeholder image or empty state
            st.markdown("""
            <div style='text-align:center; padding: 40px; border: 1px dashed rgba(255,255,255,0.2); border-radius: 10px; margin-top:20px;'>
                <p style='color: #aaa !important;'>No active inference tasks running.</p>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


with tab2:
    st.markdown("<div class='glass-container'>", unsafe_allow_html=True)
    st.markdown("## 🧠 Network Topology")
    st.markdown("<p style='color:#ccc !important;font-size:1.1rem;'>This advanced CNN architecture processes images through deeply structured convolutions, extracting hierarchical features from basic edges to complex shapes.</p>", unsafe_allow_html=True)
    
    st.markdown("""
<div class='arch-text'>
Layer (type)               Output Shape         Param #   <br>
================================================================<br>
Conv2d: 3 -> 32            [32, 32, 32]         896       <br>
ReLU                       [32, 32, 32]         0         <br>
MaxPool2d (2x2)            [32, 16, 16]         0         <br>
----------------------------------------------------------------<br>
Conv2d: 32 -> 64           [64, 16, 16]         18,496    <br>
ReLU                       [64, 16, 16]         0         <br>
MaxPool2d (2x2)            [64, 8, 8]           0         <br>
----------------------------------------------------------------<br>
Conv2d: 64 -> 128          [128, 8, 8]          73,856    <br>
ReLU                       [128, 8, 8]          0         <br>
MaxPool2d (2x2)            [128, 4, 4]          0         <br>
----------------------------------------------------------------<br>
Linear: 2048 -> 256        [256]                524,544   <br>
ReLU                       [256]                0         <br>
Linear: 256 -> 10          [10]                 2,570     <br>
================================================================<br>
Total params: 620,362<br>
Trainable params: 620,362<br>
Non-trainable params: 0<br>
</div>
""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown("<div class='glass-container'>", unsafe_allow_html=True)
    st.markdown("## 📊 Model & Training Details")
    
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Training Hyperparameters")
        st.markdown("""
        <ul style='color:#ccc; line-height: 1.8; font-size:1.1rem;'>
            <li><b>Dataset Profile:</b> Custom mapped CIFAR-10</li>
            <li><b>Resolution Space:</b> 32x32px RGB tensors</li>
            <li><b>Batch Strategy:</b> Mini-batch gradient descent</li>
            <li><b>Loss Objective:</b> Categorical Cross-Entropy</li>
            <li><b>Optimizer Target:</b> Adam (Adaptive Moment Estimation)</li>
        </ul>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("### Deployment Spec")
        st.markdown("""
        <ul style='color:#ccc; line-height: 1.8; font-size:1.1rem;'>
            <li><b>Backend Engine:</b> PyTorch 2.x</li>
            <li><b>Inference Device:</b> Dynamic (CPU/CUDA)</li>
            <li><b>Frontend Runtime:</b> Streamlit Optimized</li>
            <li><b>Memory Footprint:</b> ~2.5 MB (Quantization Ready)</li>
            <li><b>Scalability:</b> Docker Cloud/HuggingFace Spaces compatible</li>
        </ul>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
