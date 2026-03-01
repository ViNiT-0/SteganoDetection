"""
train_model.py  –  Train the StegoNet classifier.

Usage:
    python train_model.py [--data data] [--epochs 15] [--batch 16] [--lr 1e-4]
                          [--workers 4] [--no-freeze-hp]
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ─────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────

class StegoNet(nn.Module):
    """
    Lightweight steganalysis CNN for 128×128 grayscale images.

    The first layer is a fixed high-pass filter (Laplacian-like) that
    emphasises residual noise left by LSB embedding – exactly the signal
    a steganalysis network should look for.  The filter is frozen by
    default so gradient updates cannot wash it out.
    """

    HP_KERNEL = torch.tensor(
        [[[[-1., -1., -1.],
           [-1.,  8., -1.],
           [-1., -1., -1.]]]]
    )

    def __init__(self, freeze_hp: bool = True):
        super().__init__()

        self.hp_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.hp_filter.weight.data = self.HP_KERNEL.clone()
        if freeze_hp:
            for p in self.hp_filter.parameters():
                p.requires_grad = False

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 64×64
            nn.Dropout2d(0.1),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 32×32
            nn.Dropout2d(0.1),

            # Block 3  (extra depth vs. original)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # → 16×16
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hp_filter(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def build_transforms(augment: bool):
    base = [
        transforms.Resize((128, 128)),
        transforms.Grayscale(num_output_channels=1),
    ]
    if augment:
        base += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
        ]
    base += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
    return transforms.Compose(base)


def accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    preds = outputs.argmax(dim=1)
    return (preds == labels).float().mean().item()


# ─────────────────────────────────────────────
#  Training loop
# ─────────────────────────────────────────────

def train(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    # ── Datasets ──────────────────────────────
    train_dir = os.path.join(args.data, "train")
    val_dir   = os.path.join(args.data, "val")

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(
            f"Training folder '{train_dir}' not found.\n"
            "Run data_factory.py first."
        )

    train_ds = datasets.ImageFolder(train_dir, transform=build_transforms(augment=True))
    print(f"Class mapping: {train_ds.class_to_idx}")   # shows clean=0 / stego=1

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=(device.type == "cuda"),
    )

    val_loader = None
    if os.path.isdir(val_dir):
        val_ds = datasets.ImageFolder(val_dir, transform=build_transforms(augment=False))
        val_loader = DataLoader(
            val_ds, batch_size=args.batch, shuffle=False,
            num_workers=args.workers, pin_memory=(device.type == "cuda"),
        )
    else:
        print(f"[WARN] No val folder found at '{val_dir}'. Skipping validation.")

    # ── Model ─────────────────────────────────
    model     = StegoNet(freeze_hp=not args.no_freeze_hp).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0

    # ── Epoch loop ────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = total_acc = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc  += accuracy(outputs, labels)

        n = len(train_loader)
        train_loss = total_loss / n
        train_acc  = total_acc  / n * 100

        # ── Validation ────────────────────────
        val_str = ""
        if val_loader is not None:
            model.eval()
            v_loss = v_acc = 0.0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    v_loss += criterion(outputs, labels).item()
                    v_acc  += accuracy(outputs, labels)
            nv      = len(val_loader)
            val_acc = v_acc / nv * 100
            val_str = f"  |  Val Loss: {v_loss/nv:.4f}  Val Acc: {val_acc:.1f}%"

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), "stego_model_best.pth")

        print(f"Epoch [{epoch:2d}/{args.epochs}]  "
              f"Loss: {train_loss:.4f}  Acc: {train_acc:.1f}%"
              + val_str)

        scheduler.step()

    # Always save the final model
    torch.save(model.state_dict(), "stego_model.pth")
    print("\n✓ Training complete.")
    print("  Final model  →  stego_model.pth")
    if val_loader is not None:
        print(f"  Best val model → stego_model_best.pth  (val acc: {best_val_acc:.1f}%)")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train StegoNet")
    p.add_argument("--data",         default="data",  help="Dataset root")
    p.add_argument("--epochs",       type=int,   default=15)
    p.add_argument("--batch",        type=int,   default=16)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--workers",      type=int,   default=4,
                   help="DataLoader worker processes")
    p.add_argument("--no-freeze-hp", action="store_true",
                   help="Allow the high-pass filter weights to be trained")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
