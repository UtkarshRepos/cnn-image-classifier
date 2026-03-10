# src/predict.py
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(4*4*128, 256), nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

# Transformation
transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Lazy-load model function
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), "../model/cnn_model.pth")
    model = CNN()
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

# Predict function
def predict(image: Image.Image):
    model = load_model()  # model loads only when prediction is needed
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
        _, pred = torch.max(outputs, 1)
    return pred.item()