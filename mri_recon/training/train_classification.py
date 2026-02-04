from typing import Dict

import os
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.metrics import accuracy_f1


def train_classification(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    epochs: int = 50,
    lr: float = 1e-3,
    save_dir: str = "./experiments/cls",
) -> Dict[str, list]:
    os.makedirs(save_dir, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_f1 = -1.0
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_epoch = 0.0
        for x, y, _ in tqdm(train_loader, desc=f"Train {epoch}/{epochs}"):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss_epoch += loss.item() * x.size(0)
        train_loss_epoch /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss_epoch = 0.0
        preds_all = []
        targets_all = []
        with torch.no_grad():
            for x, y, _ in tqdm(val_loader, desc=f"Valid {epoch}/{epochs}"):
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                val_loss_epoch += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                preds_all.append(preds.cpu())
                targets_all.append(y.cpu())
        val_loss_epoch /= len(val_loader.dataset)
        preds_all = torch.cat(preds_all)
        targets_all = torch.cat(targets_all)
        acc, f1 = accuracy_f1(preds_all, targets_all, num_classes=num_classes)

        history["train_loss"].append(train_loss_epoch)
        history["val_loss"].append(val_loss_epoch)
        history["val_acc"].append(acc.item())
        history["val_f1"].append(f1.item())

        # Save latest
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
        }, os.path.join(save_dir, "latest.pt"))

        # Save best
        if f1.item() > best_f1:
            best_f1 = f1.item()
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history,
            }, os.path.join(save_dir, "best.pt"))

    return history


