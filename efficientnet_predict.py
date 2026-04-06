import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F
from torch.amp import autocast
from torchvision import transforms
from PIL import Image

from efficientnet import get_efficientnet, unfreeze_layers


def predict_image(image_path, model_path=None):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    if model_path is None:
        model_path = os.path.join(BASE_DIR, "best_efficientnet_myopia.pth")

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = device.type
    print("Using device:", device)

    # Must match ImageFolder alphabetical order
    class_names = ["myopia", "normal", "pathological_myopia"]

    # Must match val/test transform in dataloader.py — 224px for B0
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image        = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(
        device, memory_format=torch.channels_last
    )

    # Must unfreeze to correctly load Phase 2 checkpoint
    model = get_efficientnet(num_classes=3)
    model = unfreeze_layers(model, layers=("features.6", "features.7", "features.8"))
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model = model.to(device, memory_format=torch.channels_last)
    model.eval()

    with torch.no_grad():
        with autocast(device_type=device_type):
            outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1).squeeze()

    pred_idx   = torch.argmax(probs).item()
    prediction = class_names[pred_idx]
    confidence = probs[pred_idx].item() * 100

    print("\n===== PREDICTION RESULT =====")
    print(f"Image      : {image_path}")
    print(f"Prediction : {prediction.upper()}")
    print(f"Confidence : {confidence:.2f}%")
    print("\nAll class probabilities:")
    for cls, prob in zip(class_names, probs.tolist()):
        bar = "█" * int(prob * 30)
        print(f"  {cls:25s}: {prob*100:5.2f}%  {bar}")

    return prediction, confidence


if __name__ == "__main__":
    BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

    image_path = os.path.join(PARENT_DIR, "ScanImages", "Ndemo17.jpg")
    predict_image(image_path)