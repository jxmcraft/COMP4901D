"""Compute AE reconstruction error and PEM one-step prediction error."""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

import numpy as np
import torch

from anomaly_monitor import config
from anomaly_monitor.models import Autoencoder, PredictionModel


class InferenceEngine:
    def __init__(
        self,
        ae_model: Autoencoder,
        pem_model: PredictionModel,
        device: str | torch.device = "cpu",
        history_len: int = config.PEM_HISTORY,
        feature_dim: int = config.AE_INPUT_DIM,
    ) -> None:
        self.device = torch.device(device)
        self.ae = ae_model.to(self.device).eval()
        self.pem = pem_model.to(self.device).eval()
        self.history_len = history_len
        self.feature_dim = feature_dim
        self._history: Deque[np.ndarray] = deque(maxlen=history_len)

    def reset_history(self) -> None:
        self._history.clear()

    @torch.inference_mode()
    def compute_scores(self, feature_vec: np.ndarray) -> Tuple[float, float]:
        x = torch.from_numpy(feature_vec.astype(np.float32)).unsqueeze(0).to(self.device)
        recon = self.ae(x)
        ae_score = float(torch.mean((recon - x) ** 2).item())

        feat = feature_vec.astype(np.float32).copy()
        if len(self._history) < self.history_len:
            pem_score = float(ae_score)
            self._history.append(feat)
            return ae_score, pem_score
        seq = np.stack(list(self._history), axis=0)
        t = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        pred = self.pem(t)
        actual = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        pem_score = float(torch.mean((pred - actual) ** 2).item())
        self._history.append(feat)
        return ae_score, pem_score
