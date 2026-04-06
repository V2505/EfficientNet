import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from efficientnet import get_efficientnet, unfreeze_layers
from gradcam_utils import GradCAM


def run():
    BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
    PARENT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

    MODEL_PATH    = os.path.join(BASE_DIR,   "best_efficientnet_myopia.pth")
    INPUT_FOLDER  = os.path.join(PARENT_DIR, "ScanImages")
    OUTPUT_FOLDER = os.path.join(BASE_DIR,   "results")

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = ["myopia", "normal", "pathological_myopia"]

    # Match val/test transform — 224px for B0 (was incorrectly 300px before)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Must unfreeze to correctly load Phase 2 checkpoint
    model = get_efficientnet(num_classes=3)
    model = unfreeze_layers(model, layers=("features.6", "features.7", "features.8"))
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model = model.to(device)
    model.eval()

    # Last conv layer of EfficientNet-B0
    target_layer = model.features[-1]
    cam = GradCAM(model, target_layer)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    image_files = [
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    if not image_files:
        print(f"No images found in: {INPUT_FOLDER}")
        return

    print(f"Processing {len(image_files)} images from: {INPUT_FOLDER}")

    for fname in image_files:
        img_path = os.path.join(INPUT_FOLDER, fname)
        img      = Image.open(img_path).convert("RGB")
        orig     = np.array(img)

        x = transform(img).unsqueeze(0).to(device)
        x.requires_grad_(True)

        with torch.enable_grad():
            pred = torch.argmax(model(x), dim=1).item()
            heat = cam.generate(x, pred)

        heat     = cv2.resize(heat, (orig.shape[1], orig.shape[0]))
        heat     = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
        orig_bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
        overlay  = cv2.addWeighted(orig_bgr, 0.6, heat, 0.4, 0)

        label = class_names[pred].upper()
        cv2.putText(overlay, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        out_path = os.path.join(OUTPUT_FOLDER, f"gradcam_{class_names[pred]}_{fname}")
        cv2.imwrite(out_path, overlay)
        print(f"  Saved: {out_path}  →  {label}")

    print(f"\nDone. {len(image_files)} GradCAM images saved to: {OUTPUT_FOLDER}")


if __name__ == "__main__":
    run()