from typing import Dict

import os
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.metrics import psnr, ssim3d


def train_reconstruction(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    lr: float = 1e-3,
    save_dir: str = "./experiments/recon",
) -> Dict[str, list]:
    os.makedirs(save_dir, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
    }

    best_ssim = -1.0
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_epoch = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"Train {epoch}/{epochs}"):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            y_hat = model(x)
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()
            train_loss_epoch += loss.item() * x.size(0)
        train_loss_epoch /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss_epoch = 0.0
        all_psnr = []
        all_ssim = []
        with torch.no_grad():
            for x, y, _ in tqdm(val_loader, desc=f"Valid {epoch}/{epochs}"):
                x = x.to(device)
                y = y.to(device)
                y_hat = model(x)
                loss = criterion(y_hat, y)
                val_loss_epoch += loss.item() * x.size(0)
                all_psnr.append(psnr(y_hat, y))
                all_ssim.append(ssim3d(y_hat, y))
        val_loss_epoch /= len(val_loader.dataset)
        psnr_mean = torch.cat(all_psnr).mean().item()
        ssim_mean = torch.cat(all_ssim).mean().item()

        history["train_loss"].append(train_loss_epoch)
        history["val_loss"].append(val_loss_epoch)
        history["val_psnr"].append(psnr_mean)
        history["val_ssim"].append(ssim_mean)

        # Save latest
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
        }, os.path.join(save_dir, "latest.pt"))

        # Save best
        if ssim_mean > best_ssim:
            best_ssim = ssim_mean
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history,
            }, os.path.join(save_dir, "best.pt"))

    return history


