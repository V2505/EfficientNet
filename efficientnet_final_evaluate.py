import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.amp import autocast
from sklearn.metrics import classification_report, confusion_matrix

from efficientnet import get_efficientnet, unfreeze_layers
from dataloader import get_dataloaders


def main():
    DATA_DIR   = r"C:\ML\Final Project\Myopia_ResNet\Myopia_ResNet\dataset"
    MODEL_PATH = r"C:\ML\Final Project\Myopia_ResNet\Myopia_ResNet\EfficientNet\best_efficientnet_myopia.pth"

    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_type = device.type
    print("Using device :", device)
    print("Dataset path :", DATA_DIR)
    print("Model path   :", MODEL_PATH)

    # num_workers=0 — safe for evaluation, no persistent_workers conflict
    _, _, test_loader, class_names = get_dataloaders(
        DATA_DIR, batch_size=64, num_workers=0
    )

    # Must unfreeze to match Phase 2 checkpoint keys
    model = get_efficientnet(num_classes=3)
    model = unfreeze_layers(model, layers=("features.6", "features.7", "features.8"))
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model = model.to(device, memory_format=torch.channels_last)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, memory_format=torch.channels_last)
            with autocast(device_type=device_type):
                outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())

    correct  = sum(p == t for p, t in zip(y_pred, y_true))
    accuracy = correct / len(y_true) * 100
    print(f"\nOverall Accuracy : {accuracy:.2f}%")

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    print("Confusion Matrix:\n")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    print("\nPer-class Accuracy:")
    for i, cls in enumerate(class_names):
        cls_correct = cm[i, i]
        cls_total   = cm[i].sum()
        print(f"  {cls:25s}: {cls_correct}/{cls_total} "
              f"({100*cls_correct/cls_total:.1f}%)")


if __name__ == "__main__":
    main()