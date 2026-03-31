"""Fine-tune degraded models on a buffer of normal feature vectors."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch

from anomaly_monitor import config
from anomaly_monitor.models import (
    Autoencoder,
    PredictionModel,
    train_autoencoder,
    train_prediction_model,
)


class Adaptation:
    def __init__(
        self,
        ae_model: Autoencoder,
        pem_model: PredictionModel,
        device: str | torch.device = "cpu",
    ) -> None:
        self.ae = ae_model
        self.pem = pem_model
        self.device = torch.device(device)

    def fine_tune_model(
        self,
        model_name: str,
        normal_buffer: Sequence[np.ndarray],
        epochs: int = config.FINE_TUNE_EPOCHS,
        lr: float = config.FINE_TUNE_LR,
    ) -> None:
        if len(normal_buffer) < 8:
            return
        feats = np.stack([np.asarray(x, dtype=np.float32).ravel() for x in normal_buffer], axis=0)
        if model_name == "ae":
            train_autoencoder(self.ae, feats, epochs=epochs, lr=lr, device=self.device)
            self.ae.eval()
        elif model_name == "pem":
            train_prediction_model(
                self.pem,
                feats,
                history=config.PEM_HISTORY,
                epochs=epochs,
                lr=lr,
                device=self.device,
            )
            self.pem.eval()

    def fine_tune_degraded(
        self,
        degraded: List[str],
        normal_buffer: Sequence[np.ndarray],
    ) -> None:
        for name in degraded:
            self.fine_tune_model(name, normal_buffer)
