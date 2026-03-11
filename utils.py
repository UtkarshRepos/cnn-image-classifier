import torch
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
from model_loader import CLASS_LABELS

def preprocess_image(image: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])
    return transform(image).unsqueeze(0)

def get_prediction(model, image: Image.Image):
    image_tensor = preprocess_image(image)
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1).squeeze()
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    top5_prob, top5_idx = torch.topk(probabilities, min(5, len(CLASS_LABELS)))
    
    results = []
    for i in range(len(top5_idx)):
        results.append({
            "class": CLASS_LABELS[top5_idx[i].item()],
            "confidence": top5_prob[i].item() * 100
        })
        
    return CLASS_LABELS[predicted_idx.item()], confidence.item() * 100, results
