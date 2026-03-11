---
title: NeuVision AI - CNN Image Classification
emoji: 🚀
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8501
tags:
  - streamlit
  - deep-learning
  - computer-vision
  - pytorch
pinned: false
short_description: Interactive portfolio for a CNN Image Classifier
---

# NeuVision AI - CNN Image Classifier Dashboard

A production-level AI web application designed and built to serve as an interactive portfolio for showcasing Convolutional Neural Networks (CNN).

## Features

- **Upload & Classify**: Upload `JPG`, `JPEG`, or `PNG` images.
- **Real-Time Inference**: Powered by PyTorch locally or in the cloud.
- **Glassmorphic UI**: Futuristic 3D aesthetic with a modern dark theme and particle-inspired animations.
- **Educational Insights**: Detailed view of model architecture and training hyperparameters.
- **Visual Confidence**: Dynamic probability distributions plotted using Plotly.

## Project Structure

```
project/
├── streamlit_app.py     # Main Streamlit web application
├── model_loader.py      # Module for PyTorch loading & model definition
├── utils.py             # Image preprocessing and confidence extraction
├── requirements.txt     # Python dependencies
├── Dockerfile           # Docker deployment configuration
├── README.md            # Documentation
└── model/
    └── cnn_model.pth    # Trained CNN weights
```

## Local Installation

1. Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/UtkarshRepos/cnn-image-classifier.git
cd cnn-image-classifier
```

2. Create a virtual environment (optional but recommended):

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate
```

3. Install required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit Application:

```bash
streamlit run streamlit_app.py
```

## Cloud Deployment Guide

### Hugging Face Spaces (Docker)

This repository is pre-configured to automatically deploy to Hugging Face Spaces using Docker.

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and create a new Space.
2. Select **Docker** as the Space SDK.
3. Push the entire content of this repository (including `Dockerfile`, `streamlit_app.py`, `model_loader.py`, `utils.py`, `requirements.txt`, and the `model/` folder) to the Hugging Face remote repository.
4. The space will automatically build the Docker image and launch the app on port 8501.

### Streamlit Cloud

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click **"New App"**.
4. Select the repository, branch, and set `streamlit_app.py` as the main file path.
5. Click **"Deploy"**.

## Optimization Note

The model is wrapped with `@st.cache_resource(show_spinner=False)` to guarantee that it is loaded only once across the lifetime of the engine, significantly improving inference speed for subsequent predictions and maximizing memory efficiency.
