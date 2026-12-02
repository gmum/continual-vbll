"""Train the feature extractor ONLY on task 0, then freeze it"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from quadvbll.protocol import CODE_DIM, ENCODER_BATCH, ENCODER_EPOCHS, ENCODER_LR

_VBLL_ROOT = Path(__file__).resolve().parents[3] / "ALL_O" / "vbll"
if _VBLL_ROOT.is_dir() and str(_VBLL_ROOT) not in sys.path:
    sys.path.insert(0, str(_VBLL_ROOT))

import vbll

class LeNet5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(2))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, CODE_DIM))

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(flat.reshape(-1, 1, 28, 28)))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_encoder(images: np.ndarray, labels: np.ndarray, seed: int, num_classes: int) -> LeNet5:
    """Train the original five-epoch task-0 encoder on normalized pixels."""
    _seed(seed)
    encoder = LeNet5()
    # Keep the original class count, even though task 0 contains only 0 and 1
    head = vbll.DiscClassification(
        CODE_DIM, num_classes, 1.0 / len(labels), parameterization="dense",
    )
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=ENCODER_LR,
    )
    generator = torch.Generator().manual_seed(seed)
    data = torch.from_numpy(np.asarray(images, dtype=np.float32))
    target = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    encoder.train()
    for _epoch in range(ENCODER_EPOCHS):
        order = torch.randperm(len(target), generator=generator)
        for start in range(0, len(target), ENCODER_BATCH):
            index = order[start:start + ENCODER_BATCH]
            loss = head(encoder(data[index])).train_loss_fn(target[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    # No later task is allowed to update this encoder.
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


@torch.no_grad()
def encode(encoder: LeNet5, images: np.ndarray) -> np.ndarray:
    encoder.eval()
    rows = []
    data = torch.from_numpy(np.asarray(images, dtype=np.float32))
    for start in range(0, len(data), 1024):
        rows.append(encoder(data[start:start + 1024]).double().cpu().numpy())
    return np.concatenate(rows)
