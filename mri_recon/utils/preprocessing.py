from typing import Tuple

import torch


def center_crop_3d(x: torch.Tensor, size: Tuple[int, int, int]) -> torch.Tensor:
    """Center crop a (N,C,D,H,W) tensor to size (D,H,W)."""
    assert x.ndim == 5
    _, _, D, H, W = x.shape
    d, h, w = size
    sd = max((D - d) // 2, 0)
    sh = max((H - h) // 2, 0)
    sw = max((W - w) // 2, 0)
    return x[:, :, sd:sd+d, sh:sh+h, sw:sw+w]


def pad_to_divisible(x: torch.Tensor, div: int = 16) -> torch.Tensor:
    """Pad (N,C,D,H,W) so D,H,W are divisible by div (reflect pad)."""
    assert x.ndim == 5
    _, _, D, H, W = x.shape
    pd = (div - D % div) % div
    ph = (div - H % div) % div
    pw = (div - W % div) % div
    pad = (0, pw, 0, ph, 0, pd)  # (W_left, W_right, H_left, H_right, D_left, D_right)
    return torch.nn.functional.pad(x, pad, mode="reflect")


