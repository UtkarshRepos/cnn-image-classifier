# src/predict.py
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import requests

# -----------------------------
# Define CNN architecture
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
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
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# -----------------------------
# Model download and loading
# -----------------------------
MODEL_PATH = "cnn_model.pth"
MODEL_URL = "https://huggingface.co/utkarshrepos/cnn-model/resolve/main/cnn_model.pth"  # replace with your hosted model link

if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    r = requests.get(MODEL_URL)
    with open(MODEL_PATH, "wb") as f:
        f.write(r.content)
    print("Model downloaded!")

# Initialize model
model = CNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

# -----------------------------
# Prediction function
# -----------------------------
def predict(image: Image.Image) -> int:
    # Transform image to tensor
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])
    image_tensor = transform(image).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted_idx = torch.max(output, 1)
    return predicted_idx.item()