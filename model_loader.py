import torch
import torch.nn as nn
import streamlit as st
import os

class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        # Example architecture — replace with your actual CNN
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32*64*64, 128)  # adjust based on input size
        self.fc2 = nn.Linear(128, num_classes)  # num_classes = number of output classes

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

@st.cache_resource(show_spinner=False)
def load_model(model_path="model/cnn_model.pth"):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}.")
    
    model = CNN()
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

CLASS_LABELS = ["Cat", "Dog", "Elephant", "Lion", "Tiger", "Horse", "Sheep", "Cow", "Bird", "Monkey"]
