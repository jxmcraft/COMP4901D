"""PEM-only model for IMU anomaly detection (GRU-based next-step predictor)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from imu_pipeline import config


class PredictionModel(nn.Module):
    """GRU that predicts the next feature vector from a sequence."""

    def __init__(
        self,
        input_dim: int = config.PEM_INPUT_DIM,
        hidden_dim: int = config.PEM_HIDDEN_DIM,
        num_layers: int = config.PEM_NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, input_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (batch, time, dim) -> prediction for next timestep: (batch, dim)."""
        out, _ = self.gru(seq)
        last = out[:, -1, :]
        return self.head(last)


class SequenceDataset(Dataset):
    """Windows of length history+1 for next-step prediction."""

    def __init__(self, features: np.ndarray, history: int) -> None:
        self.history = history
        self.feats = torch.from_numpy(features.astype(np.float32))

    def __len__(self) -> int:
        return max(0, len(self.feats) - self.history)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.feats[i : i + self.history]
        target = self.feats[i + self.history]
        return seq, target


def train_prediction_model(
    model: PredictionModel,
    features: np.ndarray,
    history: int,
    epochs: int,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> PredictionModel:
    """Train PEM on feature sequences."""
    device_t = torch.device(device)
    model = model.to(device_t)
    ds = SequenceDataset(features, history)
    if len(ds) == 0:
        return model
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for seq, target in dl:
            seq = seq.to(device_t)
            target = target.to(device_t)
            opt.zero_grad()
            pred = model(seq)
            loss = loss_fn(pred, target)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if epoch % max(1, epochs // 5) == 0:
            print(f"  Epoch {epoch}/{epochs}: loss={total_loss/len(dl):.4f}")
    return model


def save_model(model: nn.Module, path: str | Path) -> None:
    """Save model state dict."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Load model state dict."""
    device_t = torch.device(device)
    try:
        state = torch.load(path, map_location=device_t, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device_t)
    model.load_state_dict(state)
    return model.to(device_t)

