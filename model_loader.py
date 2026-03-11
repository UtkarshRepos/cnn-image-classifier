import torch
import torch.nn as nn
import streamlit as st
import os
import torch.nn.functional as F

# --------------------------
# Define number of classes
# --------------------------
num_classes = 10  # <-- Replace with your actual number of output classes

class CNNModel(nn.Module):
    def __init__(self, num_classes=num_classes):
        super(CNNModel, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(4*4*128, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

@st.cache_resource(show_spinner=False)
def load_model(model_path="model/cnn_model.pth"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}.")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = CNNModel().to(device)

    # Torch versions differ in torch.load signature; keep this broadly compatible.
    state_dict = torch.load(model_path, map_location=device)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    model.eval()
    return model

CLASS_LABELS = ["Cat", "Dog", "Elephant", "Lion", "Tiger", "Horse", "Sheep", "Cow", "Bird", "Monkey"]
