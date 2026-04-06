import torch
import torch.nn as nn
from torchvision import models


def get_efficientnet(num_classes=3):
    # EfficientNet-B0: 5.3M params, native 224px, ~3-4x faster than B3
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

    # Phase-1: freeze entire backbone
    for param in model.parameters():
        param.requires_grad = False

    # Keep BN frozen in eval mode — stable ImageNet stats
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            module.track_running_stats = True

    in_features = model.classifier[1].in_features  # 1280 for B0

    # Stronger regularisation in head to prevent overfitting
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.SiLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes)
    )

    return model


def unfreeze_layers(model, layers=("features.6", "features.7", "features.8")):
    """Unfreeze specified backbone layers for Phase-2 fine-tuning."""
    for name, param in model.named_parameters():
        if any(layer in name for layer in layers):
            param.requires_grad = True

    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            if any(layer in name for layer in layers):
                module.train()
                module.track_running_stats = True

    unfrozen = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Unfrozen: {len(unfrozen)} tensors from layers {layers}")
    return model