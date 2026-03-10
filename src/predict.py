# src/predict.py
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

# ----- CNN Model Definition -----
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(4*4*128, 256),
            nn.ReLU(),
            nn.Linear(256, 10)  # adjust 10 to your number of classes
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# ----- Load Model -----
# Compute model path relative to this file
model_path = os.path.join(os.path.dirname(__file__), "../model/cnn_model.pth")

# Create model instance
model = CNN()

# Load state dict
model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))

# Set to evaluation mode
model.eval()

# ----- Image Transformation -----
transform = transforms.Compose([
    transforms.Resize((32, 32)),   # resize to same as training
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ----- Prediction Function -----
# You can import this function in your app.py / Streamlit UI
def predict(image: Image.Image):
    """
    image: PIL.Image
    returns: predicted class index (int)
    """
    image = transform(image)          # apply transformations
    image = image.unsqueeze(0)        # add batch dimension
    with torch.no_grad():             # no gradients needed
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()