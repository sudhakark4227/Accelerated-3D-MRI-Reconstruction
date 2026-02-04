import os
from typing import List, Tuple, Optional

import cv2
import numpy as np


def _natural_key(string_: str):
    import re
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", string_)]


def list_image_paths(root: str, extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")) -> List[str]:
    files = [f for f in os.listdir(root) if os.path.splitext(f)[1].lower() in extensions]
    files.sort(key=_natural_key)
    return [os.path.join(root, f) for f in files]


def stack_slices_to_volume(
    slices_dir: str,
    resize_to: Optional[Tuple[int, int]] = None,
    normalize: bool = True,
) -> np.ndarray:
    """
    Load 2D MRI slices from directory, sort, and stack into a 3D volume.

    Returns a NumPy array of shape (D, H, W) in float32, optionally normalized to [0,1].
    """
    paths = list_image_paths(slices_dir)
    if not paths:
        raise FileNotFoundError(f"No image slices found in: {slices_dir}")

    volume_slices: List[np.ndarray] = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read image: {p}")
        if resize_to is not None:
            img = cv2.resize(img, resize_to, interpolation=cv2.INTER_AREA)
        volume_slices.append(img)

    vol = np.stack(volume_slices, axis=0).astype(np.float32)
    if normalize:
        vmin = vol.min()
        vmax = vol.max()
        if vmax > vmin:
            vol = (vol - vmin) / (vmax - vmin)
        else:
            vol = np.zeros_like(vol, dtype=np.float32)
    return vol


def single_image_to_volume(
    image_path: str,
    depth: int = 16,
    resize_to: Optional[Tuple[int, int]] = (192, 192),
    normalize: bool = True,
) -> np.ndarray:
    """
    Load a single 2D image and expand it into a pseudo-3D volume by repeating along depth.

    Returns a NumPy array (D, H, W) in float32, optionally normalized to [0,1].
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    if resize_to is not None:
        img = cv2.resize(img, resize_to, interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)
    if normalize:
        vmin = float(img.min())
        vmax = float(img.max())
        if vmax > vmin:
            img = (img - vmin) / (vmax - vmin)
        else:
            img = np.zeros_like(img, dtype=np.float32)
    vol = np.repeat(img[None, ...], repeats=max(1, depth), axis=0)
    return vol


