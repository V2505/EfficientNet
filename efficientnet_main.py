import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.optim as optim

torch.backends.cudnn.benchmark = True

from efficientnet import get_efficientnet, unfreeze_layers
from dataloader import get_dataloaders
from train import train_model
from evaluate import evaluate_model


def main():
    DATA_DIR  = r"C:\ML\Final Project\Myopia_ResNet\Myopia_ResNet\dataset"
    SAVE_PATH = r"C:\ML\Final Project\Myopia_ResNet\Myopia_ResNet\EfficientNet\best_efficientnet_myopia.pth"

    BATCH_SIZE  = 64
    NUM_WORKERS = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device :", device)
    if torch.cuda.is_available():
        print(f"GPU   : {torch.cuda.get_device_name(0)}")
        print(f"CUDA  : {torch.version.cuda}")
        print(f"cuDNN : {torch.backends.cudnn.version()}")
    print("Dataset path :", DATA_DIR)
    print("Save path    :", SAVE_PATH)

    train_loader, val_loader, test_loader, class_names = get_dataloaders(
        DATA_DIR, BATCH_SIZE, num_workers=NUM_WORKERS
    )

    model = get_efficientnet(num_classes=3)
    model = model.to(device, memory_format=torch.channels_last)
    print("torch.compile skipped (Windows)")

    # ── Class-weighted loss ───────────────────────────────────────────────
    targets      = torch.tensor(train_loader.dataset.targets)
    class_counts = torch.bincount(targets).float()
    loss_weights = 1.0 / class_counts
    loss_weights = (loss_weights / loss_weights.sum() * len(class_counts)).to(device)
    print(f"Loss weights : { {class_names[i]: round(loss_weights[i].item(), 2) for i in range(len(class_names))} }")

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 1 — Train classifier head only
    # Stronger regularisation to fix normal class generalisation
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("PHASE 1: Training classifier head only")
    print("="*60)

    criterion_p1 = nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=0.1        # prevents overconfident predictions
    )
    optimizer_p1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-3          # 10x stronger than before — fights overfitting
    )
    scheduler_p1 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p1, T_max=15, eta_min=1e-6
    )

    model = train_model(
        model, train_loader, val_loader,
        criterion_p1, optimizer_p1, scheduler_p1,
        device, epochs=10, patience=5,
        save_path=SAVE_PATH, phase=1,
        use_mixup=False,
        class_names=class_names
    )

    # ══════════════════════════════════════════════════════════════════════
    # PHASE 2 — Fine-tune last 3 blocks + classifier
    # MixUp ON — improves normal/myopia boundary generalisation
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("PHASE 2: Fine-tuning last feature blocks + classifier")
    print("="*60)

    model.load_state_dict(
        torch.load(SAVE_PATH, map_location=device, weights_only=True)
    )
    model = unfreeze_layers(model, layers=("features.6", "features.7", "features.8"))

    criterion_p2 = nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=0.15       # stronger smoothing during fine-tuning
    )

    backbone_params   = [p for n, p in model.nanormd_parameters()
                         if p.requires_grad and "classifier" not in n]
    classifier_params = [p for n, p in model.named_parameters()
                         if p.requires_grad and "classifier" in n]

    optimizer_p2 = optim.AdamW([
        {"params": backbone_params,   "lr": 5e-6},   # very gentle backbone LR
        {"params": classifier_params, "lr": 5e-5},
    ], weight_decay=1e-3)

    scheduler_p2 = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p2, T_max=15, eta_min=1e-7
    )

    model = train_model(
        model, train_loader, val_loader,
        criterion_p2, optimizer_p2, scheduler_p2,
        device, epochs=20, patience=5,  # patience=5 stops before overfitting
        save_path=SAVE_PATH, phase=2,
        use_mixup=True,
        class_names=class_names
    )

    # ══════════════════════════════════════════════════════════════════════
    # FINAL EVALUATION
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "="*60)
    print("FINAL EVALUATION on Test Set")
    print("="*60)

    model.load_state_dict(
        torch.load(SAVE_PATH, map_location=device, weights_only=True)
    )
    evaluate_model(model, test_loader, class_names, device)

    final_path = r"C:\ML\Final Project\Myopia_ResNet\Myopia_ResNet\EfficientNet\efficientnet_myopia_final.pth"
    torch.save(model.state_dict(), final_path)
    print(f"\nFinal model saved: {final_path}")


if __name__ == "__main__":
    main()