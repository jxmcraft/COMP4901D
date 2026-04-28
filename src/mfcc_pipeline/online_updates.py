"""Independent online model updates for live monitoring."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence

import numpy as np
import torch

from mfcc_pipeline import config
from mfcc_pipeline.models import (
    Autoencoder,
    PredictionModel,
    train_autoencoder,
    train_prediction_model,
)


@dataclass(slots=True)
class OnlineUpdateConfig:
    enabled: bool = True
    buffer_size: int = config.ONLINE_UPDATE_BUFFER_SIZE
    min_buffer_size: int = config.ONLINE_UPDATE_MIN_BUFFER_SIZE
    score_window: int = config.ONLINE_UPDATE_SCORE_WINDOW
    update_every_windows: int = config.ONLINE_UPDATE_EVERY_WINDOWS
    update_every_seconds: float = config.ONLINE_UPDATE_EVERY_SECONDS
    learning_rate: float = config.ONLINE_UPDATE_LR
    ae_epochs: int = config.ONLINE_UPDATE_AE_EPOCHS
    pem_epochs: int = config.ONLINE_UPDATE_PEM_EPOCHS
    batch_size: int = config.ONLINE_UPDATE_BATCH_SIZE
    safe_sigma: float = config.ONLINE_UPDATE_SAFE_SIGMA
    warmup_samples: int = config.ONLINE_UPDATE_WARMUP_SAMPLES
    batch_trigger_size: int = config.ONLINE_UPDATE_BATCH_TRIGGER_SIZE
    trigger_on_drift: bool = config.ONLINE_UPDATE_ON_DRIFT
    update_mode: str = config.ONLINE_UPDATE_MODE


class OnlineUpdateManager:
    def __init__(
        self,
        ae_model: Autoencoder,
        pem_model: PredictionModel,
        device: str | torch.device = "cpu",
        config_: Optional[OnlineUpdateConfig] = None,
    ) -> None:
        self.ae = ae_model
        self.pem = pem_model
        self.device = torch.device(device)
        self.config = config_ or OnlineUpdateConfig()
        self._samples: Deque[np.ndarray] = deque(maxlen=self.config.buffer_size)
        self._ae_scores: Deque[float] = deque(maxlen=self.config.score_window)
        self._pem_scores: Deque[float] = deque(maxlen=self.config.score_window)
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason: Optional[str] = None
        self._warmup_seen = 0

    def reset(self) -> None:
        self._samples.clear()
        self._ae_scores.clear()
        self._pem_scores.clear()
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason = None
        self._warmup_seen = 0

    def buffer_size(self) -> int:
        return len(self._samples)

    def has_pending_update(self) -> bool:
        return self._pending_reason is not None

    def observe(
        self,
        feature_vec: np.ndarray,
        ae_score: float,
        pem_score: float,
        *,
        safe_sample: bool,
        drift_signal: bool = False,
    ) -> bool:
        """Store a live sample and run a scheduled update if one is due."""
        if not self.config.enabled:
            return False

        now = time.time()
        self._windows_since_update += 1
        self._ae_scores.append(float(ae_score))
        self._pem_scores.append(float(pem_score))

        if self._should_store_sample(safe_sample, ae_score, pem_score):
            self._samples.append(np.asarray(feature_vec, dtype=np.float32).ravel())
            self._warmup_seen += 1

        due_reason = self._due_reason(now, drift_signal)
        if due_reason is not None:
            if self.config.update_mode == "batch":
                self._pending_reason = due_reason
            else:
                return self._run_update(due_reason)

        if self._pending_reason is not None and len(self._samples) >= self.config.batch_trigger_size:
            return self._run_update(self._pending_reason)

        return False

    def flush(self) -> bool:
        """Run any queued batch update immediately if enough samples are buffered."""
        if self._pending_reason is None or len(self._samples) < self.config.min_buffer_size:
            return False
        return self._run_update(self._pending_reason)

    def _should_store_sample(self, safe_sample: bool, ae_score: float, pem_score: float) -> bool:
        if not safe_sample:
            return False
        if self._warmup_seen < self.config.warmup_samples:
            return True

        ae_limit = self._safe_score_limit(self._ae_scores)
        pem_limit = self._safe_score_limit(self._pem_scores)
        if ae_limit is None or pem_limit is None:
            return False
        return ae_score <= ae_limit and pem_score <= pem_limit

    def _safe_score_limit(self, scores: Sequence[float]) -> Optional[float]:
        if len(scores) < 2:
            return None
        arr = np.asarray(scores, dtype=np.float64)
        return float(np.mean(arr) + self.config.safe_sigma * np.std(arr))

    def _due_reason(self, now: float, drift_signal: bool) -> Optional[str]:
        if drift_signal and self.config.trigger_on_drift:
            return "drift"
        if self.config.update_every_windows > 0 and self._windows_since_update >= self.config.update_every_windows:
            return "frequency"
        if self.config.update_every_seconds > 0.0 and (now - self._last_update_ts) >= self.config.update_every_seconds:
            return "time"
        return None

    def _run_update(self, _reason: str) -> bool:
        if len(self._samples) < self.config.min_buffer_size:
            return False

        feats = np.stack(list(self._samples), axis=0)
        train_autoencoder(
            self.ae,
            feats,
            epochs=self.config.ae_epochs,
            lr=self.config.learning_rate,
            batch_size=self.config.batch_size,
            device=self.device,
        )
        train_prediction_model(
            self.pem,
            feats,
            history=config.PEM_HISTORY,
            epochs=self.config.pem_epochs,
            lr=self.config.learning_rate,
            batch_size=self.config.batch_size,
            device=self.device,
        )
        self.ae.eval()
        self.pem.eval()
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason = None
        return True
