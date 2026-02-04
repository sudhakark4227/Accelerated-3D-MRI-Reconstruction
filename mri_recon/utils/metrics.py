from typing import Tuple

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """
    Peak Signal-to-Noise Ratio for tensors shaped (N, C, D, H, W) or broadcastable.
    """
    mse = F.mse_loss(x, y, reduction="none").mean(dim=(1, 2, 3, 4))
    eps = 1e-8
    score = 20.0 * torch.log10(torch.tensor(max_val, device=x.device)) - 10.0 * torch.log10(mse + eps)
    return score


def _gaussian_kernel_1d(kernel_size: int, sigma: float, device) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    return g


def _ssim3d_single(x: torch.Tensor, y: torch.Tensor, kernel_size: int = 7, sigma: float = 1.5) -> torch.Tensor:
    # x,y: (1,1,D,H,W)
    device = x.device
    g = _gaussian_kernel_1d(kernel_size, sigma, device)
    gD = g.view(1, 1, kernel_size, 1, 1)
    gH = g.view(1, 1, 1, kernel_size, 1)
    gW = g.view(1, 1, 1, 1, kernel_size)

    def blur3d(z: torch.Tensor) -> torch.Tensor:
        z = F.conv3d(z, gD, padding=(kernel_size // 2, 0, 0), groups=1)
        z = F.conv3d(z, gH, padding=(0, kernel_size // 2, 0), groups=1)
        z = F.conv3d(z, gW, padding=(0, 0, kernel_size // 2), groups=1)
        return z

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu_x = blur3d(x)
    mu_y = blur3d(y)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = blur3d(x * x) - mu_x2
    sigma_y2 = blur3d(y * y) - mu_y2
    sigma_xy = blur3d(x * y) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + 1e-8)
    return ssim_map.mean()


def ssim3d(x: torch.Tensor, y: torch.Tensor, kernel_size: int = 7, sigma: float = 1.5) -> torch.Tensor:
    """
    3D SSIM for tensors shaped (N, C, D, H, W) in [0,1]. Returns per-sample scores.
    """
    if x.ndim != 5:
        raise ValueError("Input must be (N, C, D, H, W)")
    scores = []
    for i in range(x.shape[0]):
        xi = x[i:i+1]
        yi = y[i:i+1]
        scores.append(_ssim3d_single(xi, yi, kernel_size=kernel_size, sigma=sigma))
    return torch.stack(scores, dim=0)


def accuracy_f1(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute accuracy and macro F1 for multi-class classification.
    preds: (N,) predicted class indices
    targets: (N,) true class indices
    """
    correct = (preds == targets).float().mean()

    f1_per_class = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().float()
        fp = ((preds == c) & (targets != c)).sum().float()
        fn = ((preds != c) & (targets == c)).sum().float()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        f1_per_class.append(f1)
    f1_macro = torch.stack(f1_per_class).mean()
    return correct, f1_macro


