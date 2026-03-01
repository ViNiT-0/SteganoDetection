"""
check_bits.py  –  Visual LSB analysis and comparison tools.

Usage:
    # Compare a clean/stego pair side-by-side:
    python check_bits.py pair data/train/clean/img_00000.png data/train/stego/img_00000.png

    # Show LSB plane of a single image:
    python check_bits.py single <image_path>

    # Show LSB planes for bits 0-7 of a single image:
    python check_bits.py bitplanes <image_path>
"""

import argparse
import os
import sys

import cv2
import numpy as np


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def _read_gray(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] File not found: {path}")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"[ERROR] cv2 could not read: {path}")
    return img


def _save_and_show(img: np.ndarray, out_path: str, title: str) -> None:
    cv2.imwrite(out_path, img)
    print(f"Saved → {out_path}")
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _lsb_plane(img: np.ndarray, bit: int = 0) -> np.ndarray:
    """Extract bit-plane `bit` (0 = LSB) scaled to 0/255."""
    return ((img >> bit) & 1) * 255


def _add_label(img: np.ndarray, text: str, pos=(6, 18)) -> np.ndarray:
    """Overlay a white label (with dark shadow) on an image."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    shadow = (pos[0] + 1, pos[1] + 1)
    cv2.putText(out, text, shadow, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, text, pos,    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ─────────────────────────────────────────────
#  Subcommands
# ─────────────────────────────────────────────

def cmd_pair(args):
    """Side-by-side LSB comparison of a clean and stego image."""
    clean = _read_gray(args.clean)
    stego = _read_gray(args.stego)

    clean_lsb = _lsb_plane(clean).astype(np.uint8)
    stego_lsb = _lsb_plane(stego).astype(np.uint8)

    # Difference map (highlights changed pixels)
    diff = cv2.absdiff(clean_lsb, stego_lsb)
    changed = int(np.count_nonzero(diff))
    total   = diff.size
    print(f"Changed pixels: {changed}/{total}  ({changed/total*100:.1f}%)")

    panel_c = _add_label(clean_lsb, "CLEAN (LSB)")
    panel_s = _add_label(stego_lsb, "STEGO (LSB)")
    panel_d = _add_label(diff,      "DIFF")

    comparison = np.hstack((panel_c, panel_s, panel_d))
    _save_and_show(comparison, args.out, "LSB: Clean | Stego | Diff")


def cmd_single(args):
    """Display LSB plane of a single image."""
    img     = _read_gray(args.image)
    lsb     = _lsb_plane(img).astype(np.uint8)
    labeled = _add_label(lsb, f"LSB – {os.path.basename(args.image)}")
    _save_and_show(labeled, args.out, "LSB Plane")


def cmd_bitplanes(args):
    """Display all 8 bit-planes of an image in a 2×4 grid."""
    img = _read_gray(args.image)
    planes = []
    for b in range(8):
        plane   = _lsb_plane(img, b).astype(np.uint8)
        labeled = _add_label(plane, f"Bit {b}")
        planes.append(labeled)

    # Convert each to BGR so we can stack uniformly
    planes_bgr = [cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in planes]
    row1 = np.hstack(planes_bgr[:4])
    row2 = np.hstack(planes_bgr[4:])
    grid = np.vstack((row1, row2))

    _save_and_show(grid, args.out, f"Bit-Planes – {os.path.basename(args.image)}")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Visual LSB / bit-plane analysis")
    sub = p.add_subparsers(dest="cmd", required=True)

    # pair
    sp = sub.add_parser("pair", help="Compare clean vs stego LSB planes")
    sp.add_argument("clean", help="Path to clean image")
    sp.add_argument("stego", help="Path to stego image")
    sp.add_argument("--out", default="lsb_comparison.png")

    # single
    sp = sub.add_parser("single", help="Show LSB plane of one image")
    sp.add_argument("image")
    sp.add_argument("--out", default="lsb_single.png")

    # bitplanes
    sp = sub.add_parser("bitplanes", help="Show all 8 bit-planes")
    sp.add_argument("image")
    sp.add_argument("--out", default="bitplanes.png")

    return p.parse_args()


HANDLERS = {"pair": cmd_pair, "single": cmd_single, "bitplanes": cmd_bitplanes}

if __name__ == "__main__":
    args = parse_args()
    HANDLERS[args.cmd](args)
