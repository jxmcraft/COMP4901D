"""PEM-only inference engine for real-time anomaly scoring."""

from __future__ import annotations

from collections import deque
from typing import Deque

import numpy as np
import torch

from imu_pipeline import config
from imu_pipeline.models import PredictionModel


class InferenceEngine:
    """Compute PEM one-step prediction error on a stream of features."""

    def __init__(
        self,
        pem_model: PredictionModel,
        device: str | torch.device = "cpu",
        history_len: int = config.PEM_HISTORY,
        feature_dim: int = config.PEM_INPUT_DIM,
    ) -> None:
        self.device = torch.device(device)
        self.pem = pem_model.to(self.device).eval()
        self.history_len = history_len
        self.feature_dim = feature_dim
        self._history: Deque[np.ndarray] = deque(maxlen=history_len)

    def reset_history(self) -> None:
        """Clear feature history."""
        self._history.clear()

    @torch.inference_mode()
    def compute_score(self, feature_vec: np.ndarray) -> float:
        """Compute PEM prediction error score.

        Args:
            feature_vec: Feature vector of shape (feature_dim,)

        Returns:
            MSE between predicted and actual next feature.
        """
        feat = feature_vec.astype(np.float32).copy()

        if len(self._history) < self.history_len:
            # Warmup phase: use L2 norm as proxy for score
            score = float(np.mean(feat ** 2))
            self._history.append(feat)
            return score

        # Compute PEM score
        seq = np.stack(list(self._history), axis=0)
        t = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        pred = self.pem(t)
        actual = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        pem_score = float(torch.mean((pred - actual) ** 2).item())
        self._history.append(feat)
        return pem_score

