"""
detect.py  –  Detect steganographic content in an image.

Usage:
    python detect.py <image_path> [--model stego_model.pth] [--best]
"""

import argparse
import os
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# ─────────────────────────────────────────────
#  Model (must match train_model.py exactly)
# ─────────────────────────────────────────────

class StegoNet(nn.Module):
    HP_KERNEL = torch.tensor(
        [[[[-1., -1., -1.],
           [-1.,  8., -1.],
           [-1., -1., -1.]]]]
    )

    def __init__(self):
        super().__init__()

        self.hp_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.hp_filter.weight.data = self.HP_KERNEL.clone()
        # Freeze – inference only, no need to train
        for p in self.hp_filter.parameters():
            p.requires_grad = False

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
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
#  Detection logic
# ─────────────────────────────────────────────

TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

CLASSES   = ["CLEAN", "STEGO (HIDDEN DATA DETECTED)"]
BARS      = 30


def load_model(model_path: str, device: torch.device) -> StegoNet:
    if not os.path.exists(model_path):
        sys.exit(
            f"[ERROR] Model file '{model_path}' not found.\n"
            "Train the model first with:  python train_model.py"
        )
    model = StegoNet()
    # weights_only=True avoids the pickle warning in PyTorch ≥ 2.0
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        # Older PyTorch that doesn't support weights_only kwarg
        state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def detect(image_path: str, model_path: str) -> None:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )

    # ── Load model ────────────────────────────
    model = load_model(model_path, device)

    # ── Load & preprocess image ───────────────
    if not os.path.isfile(image_path):
        sys.exit(f"[ERROR] Image not found: {image_path}")

    try:
        img        = Image.open(image_path)
        img_tensor = TRANSFORM(img).unsqueeze(0).to(device)
    except Exception as exc:
        sys.exit(f"[ERROR] Could not open image: {exc}")

    # ── Inference ─────────────────────────────
    with torch.no_grad():
        logits        = model(img_tensor)
        probs         = torch.softmax(logits, dim=1)[0]
        pred_idx      = probs.argmax().item()
        clean_pct     = probs[0].item() * 100
        stego_pct     = probs[1].item() * 100

    label      = CLASSES[pred_idx]
    confidence = probs[pred_idx].item() * 100

    # ── Report ────────────────────────────────
    bar_filled = int(confidence / 100 * BARS)
    bar        = "█" * bar_filled + "░" * (BARS - bar_filled)

    print()
    print("=" * (BARS + 14))
    print("   STEGANOGRAPHY ANALYSIS REPORT")
    print("=" * (BARS + 14))
    print(f"  File      :  {os.path.basename(image_path)}")
    print(f"  Device    :  {device}")
    print(f"  Verdict   :  {'⚠️  ' if pred_idx == 1 else '✅  '}{label}")
    print(f"  Confidence:  {confidence:.1f}%  [{bar}]")
    print()
    print(f"  Clean prob:  {clean_pct:5.1f}%")
    print(f"  Stego prob:  {stego_pct:5.1f}%")
    print("=" * (BARS + 14))
    print()


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Detect steganography in an image")
    p.add_argument("image",   help="Path to the image to analyse")
    p.add_argument("--model", default="stego_model.pth",
                   help="Path to trained model weights (default: stego_model.pth)")
    p.add_argument("--best",  action="store_true",
                   help="Use stego_model_best.pth instead")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model_path = "stego_model_best.pth" if args.best else args.model
    detect(args.image, model_path)
