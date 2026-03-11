from __future__ import annotations

from typing import Tuple

import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from model_loader import CLASS_LABELS

IMAGE_SIZE: Tuple[int, int] = (32, 32)

# If your training used normalization, set these to match.
# Common ImageNet stats are (0.485,0.456,0.406)/(0.229,0.224,0.225) but only use them if you trained that way.
NORMALIZE_MEAN = None  # e.g. (0.485, 0.456, 0.406)
NORMALIZE_STD = None  # e.g. (0.229, 0.224, 0.225)


def preprocess_image(image: Image.Image) -> torch.Tensor:
    if image.mode != "RGB":
        image = image.convert("RGB")

    tfms = [transforms.Resize(IMAGE_SIZE), transforms.ToTensor()]
    if NORMALIZE_MEAN is not None and NORMALIZE_STD is not None:
        tfms.append(transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD))

    transform = transforms.Compose(tfms)
    return transform(image).unsqueeze(0)

def predict_topk(model: torch.nn.Module, image: Image.Image, topk: int = 5):
    image_tensor = preprocess_image(image)
    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1).squeeze(0)

    k = max(1, min(int(topk), probabilities.numel()))
    top_prob, top_idx = torch.topk(probabilities, k)

    pred_idx = int(top_idx[0].item())
    pred_label = CLASS_LABELS[pred_idx] if pred_idx < len(CLASS_LABELS) else str(pred_idx)
    pred_prob = float(top_prob[0].item() * 100.0)

    rows = []
    for prob, idx in zip(top_prob.tolist(), top_idx.tolist(), strict=False):
        idx_int = int(idx)
        rows.append(
            {
                "label": CLASS_LABELS[idx_int] if idx_int < len(CLASS_LABELS) else str(idx_int),
                "probability": float(prob * 100.0),
                "index": idx_int,
            }
        )

    df = pd.DataFrame(rows)
    return pred_label, pred_prob, df
