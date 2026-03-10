import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Define your CNN architecture (same as training)
class CNN(nn.Module):
    def __init__(self):
        super(CNN,self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2)
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(4*4*128, 256),
            nn.ReLU(),
            nn.Linear(256, 10)  # 10 classes
        )

    def forward(self,x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1) # Flatten
        x = self.fc_layers(x)
        return x

# Load trained model
model = CNN()
model.load_state_dict(torch.load("model/cnn_model.pth", map_location=torch.device("cpu")))
model.eval()

# Define class names (update if your dataset is different)
classes = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]

# Image preprocessing (must match training)
transform = transforms.Compose([
    transforms.Resize((32,32)),  # same input size used in training
    transforms.ToTensor()
])

def predict(image_path):
    # Load image
    image = Image.open(image_path).convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # add batch dimension

    # Prediction
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output,1)

    # Return class name
    return classes[predicted.item()]