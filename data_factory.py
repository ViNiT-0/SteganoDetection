"""
data_factory.py  –  Build the clean / stego dataset from raw images.

Usage:
    python data_factory.py [--raw raw_images] [--out data] [--size 128] [--val-split 0.2]
"""

import os
import argparse
import random
import shutil
import cv2
import numpy as np


# ─────────────────────────────────────────────
#  Steganography simulators
# ─────────────────────────────────────────────

def encode_lsb_random(image: np.ndarray) -> np.ndarray:
    """Replace every LSB with a random bit (100 % payload simulation)."""
    flat = image.flatten()
    bits = np.random.randint(0, 2, size=flat.shape, dtype=np.uint8)
    stego = (flat & np.uint8(254)) | bits
    return stego.reshape(image.shape)


def encode_lsb_partial(image: np.ndarray, ratio: float = 0.5) -> np.ndarray:
    """Replace a random *ratio* fraction of LSBs (partial payload)."""
    flat = image.flatten().copy()
    n = flat.shape[0]
    indices = np.random.choice(n, size=int(n * ratio), replace=False)
    bits = np.random.randint(0, 2, size=indices.shape, dtype=np.uint8)
    flat[indices] = (flat[indices] & np.uint8(254)) | bits
    return flat.reshape(image.shape)


STEGO_MODES = {
    "full":    encode_lsb_random,
    "partial": encode_lsb_partial,
}


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def build_dataset(raw_path: str, out_root: str, size: int,
                  val_split: float, stego_mode: str) -> None:

    encode_fn = STEGO_MODES[stego_mode]

    # Gather images
    exts = {".pgm", ".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    files = [f for f in os.listdir(raw_path)
             if os.path.splitext(f)[1].lower() in exts]

    if not files:
        print(f"[ERROR] No images found in '{raw_path}'. Aborting.")
        return

    random.shuffle(files)
    n_val   = max(1, int(len(files) * val_split))
    n_train = len(files) - n_val
    splits  = {"train": files[:n_train], "val": files[n_train:]}

    print(f"Found {len(files)} images  →  train={n_train}, val={n_val}")

    for split, split_files in splits.items():
        for label in ("clean", "stego"):
            os.makedirs(os.path.join(out_root, split, label), exist_ok=True)

        ok = skip = 0
        for i, filename in enumerate(split_files):
            src = os.path.join(raw_path, filename)
            img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"  [SKIP] Could not read: {filename}")
                skip += 1
                continue

            img_resized = cv2.resize(img, (size, size),
                                     interpolation=cv2.INTER_AREA)

            stem = f"img_{i:05d}.png"
            cv2.imwrite(os.path.join(out_root, split, "clean", stem), img_resized)

            stego = encode_fn(img_resized.copy())
            cv2.imwrite(os.path.join(out_root, split, "stego", stem), stego)
            ok += 1

            if i % 100 == 0:
                print(f"  [{split}] {i}/{len(split_files)} processed …")

        print(f"  [{split}] Done – {ok} saved, {skip} skipped.")

    print(f"\n✓ Dataset ready under '{out_root}/'")


def parse_args():
    p = argparse.ArgumentParser(description="Build steganography dataset")
    p.add_argument("--raw",       default="raw_images", help="Raw image folder")
    p.add_argument("--out",       default="data",       help="Output root folder")
    p.add_argument("--size",      type=int, default=128, help="Resize to NxN px")
    p.add_argument("--val-split", type=float, default=0.2,
                   help="Fraction of data for validation (default 0.2)")
    p.add_argument("--stego-mode", choices=list(STEGO_MODES), default="full",
                   help="Steganography simulation method")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(args.raw, args.out, args.size, args.val_split, args.stego_mode)
