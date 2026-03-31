"""MFCC and spectral features with optional running normalisation."""

from __future__ import annotations

from typing import Optional

import librosa
import numpy as np

from anomaly_monitor import config


class FeatureExtractor:
    """16-dim features: 13 MFCCs + centroid + rolloff + ZCR."""

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        n_mfcc: int = config.N_MFCC,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self._sum: Optional[np.ndarray] = None
        self._sum_sq: Optional[np.ndarray] = None
        self._count = 0
        self._eps = 1e-8

    def reset_norm(self) -> None:
        self._sum = None
        self._sum_sq = None
        self._count = 0

    def update_norm(self, feature: np.ndarray) -> None:
        """Online update of mean/variance statistics (call on normal windows only)."""
        x = np.asarray(feature, dtype=np.float64).ravel()
        if self._sum is None:
            self._sum = x.copy()
            self._sum_sq = (x * x).copy()
            self._count = 1
            return
        self._sum = self._sum + x
        self._sum_sq = self._sum_sq + x * x
        self._count += 1

    def _mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        if self._count == 0 or self._sum is None:
            z = np.zeros(self.n_mfcc + 3, dtype=np.float64)
            return z, np.ones_like(z)
        mean = self._sum / self._count
        var = np.maximum(self._sum_sq / self._count - mean * mean, self._eps)
        std = np.sqrt(var)
        return mean, std

    def extract(self, window: np.ndarray) -> np.ndarray:
        """Compute raw (unnormalised) feature vector from audio window."""
        y = np.asarray(window, dtype=np.float32)
        if y.size < self.sample_rate // 10:
            return np.zeros(self.n_mfcc + 3, dtype=np.float32)
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=512,
            hop_length=256,
        )
        mfcc_mean = np.mean(mfcc, axis=1)
        centroid = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sample_rate)
        zcr = librosa.feature.zero_crossing_rate(y)
        extra = np.array(
            [
                float(np.mean(centroid)),
                float(np.mean(rolloff)),
                float(np.mean(zcr)),
            ],
            dtype=np.float32,
        )
        vec = np.concatenate([mfcc_mean.astype(np.float32), extra])
        return vec

    def normalise(self, feature: np.ndarray) -> np.ndarray:
        """Apply running z-score if statistics exist; else return feature."""
        if self._count == 0:
            return np.asarray(feature, dtype=np.float32)
        mean, std = self._mean_std()
        return ((np.asarray(feature, dtype=np.float64) - mean) / (std + self._eps)).astype(
            np.float32
        )
