from typing import List

import torch
import torch.nn as nn


class Classifier3D(nn.Module):
    """
    A compact 3D CNN classifier for volumes (1,D,H,W) -> logits (C).
    """

    def __init__(self, num_classes: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        c = base_ch
        self.features = nn.Sequential(
            nn.Conv3d(1, c, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),

            nn.Conv3d(c, c * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),

            nn.Conv3d(c * 2, c * 4, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(c * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(c * 4, c * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(c * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        logits = self.head(f)
        return logits


