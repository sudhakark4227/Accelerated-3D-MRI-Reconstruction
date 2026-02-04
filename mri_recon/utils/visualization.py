import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def _ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _contrast_stretch(img: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    lo = np.percentile(img, p_low)
    hi = np.percentile(img, p_high)
    if hi <= lo:
        return np.clip(img, 0.0, 1.0)
    x = (img - lo) / (hi - lo)
    return np.clip(x, 0.0, 1.0)


def save_slice_grid(volume: np.ndarray, out_path: str, num_slices: int = 12, title: Optional[str] = None, enhance_contrast: bool = True) -> None:
    """Save evenly spaced slices from a 3D volume (D,H,W) with optional contrast enhancement."""
    _ensure_dir(out_path)
    D = volume.shape[0]
    idxs = np.linspace(0, D - 1, num=min(num_slices, D)).astype(int)
    cols = 4
    rows = int(np.ceil(len(idxs) / cols))
    plt.figure(figsize=(cols * 3.2, rows * 3.2))
    for i, idx in enumerate(idxs):
        plt.subplot(rows, cols, i + 1)
        img = volume[idx]
        if enhance_contrast:
            img = _contrast_stretch(img)
        plt.imshow(img, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        plt.title(f"z={idx}")
    if title:
        plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, facecolor="#0b1020", edgecolor="#0b1020")
    plt.close()


def save_volume_comparison(inp: np.ndarray, recon: np.ndarray, out_path: str, num_slices: int = 8, enhance_contrast: bool = True) -> None:
    """Side-by-side comparison of input vs reconstructed slices, with optional contrast enhancement."""
    _ensure_dir(out_path)
    D = min(inp.shape[0], recon.shape[0])
    idxs = np.linspace(0, D - 1, num=min(num_slices, D)).astype(int)

    cols = 2
    rows = len(idxs)
    plt.figure(figsize=(cols * 4.2, rows * 3.2))
    for r, idx in enumerate(idxs):
        plt.subplot(rows, cols, r * cols + 1)
        img_in = inp[idx]
        if enhance_contrast:
            img_in = _contrast_stretch(img_in)
        plt.imshow(img_in, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        if r == 0:
            plt.title("Input")

        plt.subplot(rows, cols, r * cols + 2)
        img_re = recon[idx]
        if enhance_contrast:
            img_re = _contrast_stretch(img_re)
        plt.imshow(img_re, cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        if r == 0:
            plt.title("Reconstruction")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, facecolor="#0b1020", edgecolor="#0b1020")
    plt.close()


def plot_training_curves(log: dict, out_path: str, title: Optional[str] = None) -> None:
    """Plot losses/metrics logged as dict of lists."""
    _ensure_dir(out_path)
    plt.figure(figsize=(8, 5))
    for k, v in log.items():
        if isinstance(v, (list, tuple)) and len(v) > 0:
            plt.plot(v, label=k)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


