"""Autoencoder and GRU prediction-error models."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from anomaly_monitor import config


class Autoencoder(nn.Module):
    """MLP autoencoder for feature vectors."""

    def __init__(
        self,
        input_dim: int = config.AE_INPUT_DIM,
        hidden_dims: Tuple[int, ...] = config.AE_HIDDEN_DIMS,
    ) -> None:
        super().__init__()
        enc_layers: List[nn.Module] = []
        dec_layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.ReLU(inplace=True)])
            prev = h
        bottleneck = hidden_dims[-1]
        self.encoder = nn.Sequential(*enc_layers)
        prev = bottleneck
        for h in reversed(hidden_dims[:-1]):
            dec_layers.extend([nn.Linear(prev, h), nn.ReLU(inplace=True)])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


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
        """seq: (batch, time, dim) -> prediction for last timestep: (batch, dim)."""
        out, _ = self.gru(seq)
        last = out[:, -1, :]
        return self.head(last)


class FeatureDataset(Dataset):
    """Rows of feature vectors for AE."""

    def __init__(self, features: np.ndarray) -> None:
        self.x = torch.from_numpy(features.astype(np.float32))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.x[i]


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


def train_autoencoder(
    model: Autoencoder,
    features: np.ndarray,
    epochs: int,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> Autoencoder:
    device_t = torch.device(device)
    model = model.to(device_t)
    ds = FeatureDataset(features)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch in dl:
            batch = batch.to(device_t)
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
    return model


def train_prediction_model(
    model: PredictionModel,
    features: np.ndarray,
    history: int,
    epochs: int,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
) -> PredictionModel:
    device_t = torch.device(device)
    model = model.to(device_t)
    ds = SequenceDataset(features, history)
    if len(ds) == 0:
        return model
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for seq, target in dl:
            seq = seq.to(device_t)
            target = target.to(device_t)
            opt.zero_grad()
            pred = model(seq)
            loss = loss_fn(pred, target)
            loss.backward()
            opt.step()
    return model


def save_model(model: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    device_t = torch.device(device)
    try:
        state = torch.load(path, map_location=device_t, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device_t)
    model.load_state_dict(state)
    return model.to(device_t)
