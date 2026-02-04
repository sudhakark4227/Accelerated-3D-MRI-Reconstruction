from typing import Optional, Tuple, List

import torch
import torch.nn.functional as F


@torch.no_grad()
def reconstruct_volume(model: torch.nn.Module, volume: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Run a 3D reconstruction model on a single volume.
    volume: (1, 1, D, H, W) float in [0,1]
    Returns: (1, 1, D, H, W)
    """
    model.eval()
    x = volume.to(device)
    y = model(x)
    return y.clamp(0.0, 1.0).cpu()


@torch.no_grad()
def classify_volume(model: torch.nn.Module, volume: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Run a 3D classifier model on a single volume.
    volume: (1, 1, D, H, W) float in [0,1]
    Returns: logits (1, C)
    """
    model.eval()
    x = volume.to(device)
    logits = model(x)
    return logits.cpu()


