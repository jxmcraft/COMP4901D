"""IMU feature extraction: convert raw sensor data to fixed-dim feature vectors."""

from __future__ import annotations

from typing import Optional

import numpy as np

from imu_pipeline import config


class FeatureExtractor:
    """Extract 30-dim features from 6-axis IMU (accel + gyro).

    Per-axis statistics: mean, std, RMS, peak, kurtosis.
    Includes optional running z-score normalization.
    """

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE_HZ,
        feature_dim: int = config.FEATURE_DIM,
        stats: tuple[str, ...] = config.FEATURE_STATS,
    ) -> None:
        self.sample_rate = sample_rate
        self.feature_dim = feature_dim
        self.stats = stats
        self._sum: Optional[np.ndarray] = None
        self._sum_sq: Optional[np.ndarray] = None
        self._count = 0
        self._eps = 1e-8

    def reset_norm(self) -> None:
        """Clear running normalization statistics."""
        self._sum = None
        self._sum_sq = None
        self._count = 0

    def update_norm(self, feature: np.ndarray) -> None:
        """Update running mean/variance on a feature vector (call on normal windows only)."""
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
        """Compute current running mean and std."""
        if self._count == 0 or self._sum is None:
            z = np.zeros(self.feature_dim, dtype=np.float64)
            return z, np.ones_like(z)
        mean = self._sum / self._count
        var = np.maximum(self._sum_sq / self._count - mean * mean, self._eps)
        std = np.sqrt(var)
        return mean, std

    def extract(self, imu_window: np.ndarray) -> np.ndarray:
        """Compute raw (unnormalised) feature vector from IMU window.

        Args:
            imu_window: array of shape (N, 6) with columns [ax, ay, az, gx, gy, gz]

        Returns:
            Feature vector of shape (30,) with per-axis statistics.
        """
        window = np.asarray(imu_window, dtype=np.float32)
        if window.ndim == 1:
            window = window.reshape(-1, 6)
        if window.shape[1] != 6:
            raise ValueError(f"Expected 6 columns (ax, ay, az, gx, gy, gz), got {window.shape[1]}")
        if window.size == 0:
            return np.zeros(self.feature_dim, dtype=np.float32)

        features = []
        for axis_idx in range(6):
            axis_data = window[:, axis_idx]
            axis_features = []

            if "mean" in self.stats:
                axis_features.append(float(np.mean(axis_data)))
            if "std" in self.stats:
                axis_features.append(float(np.std(axis_data)))
            if "rms" in self.stats:
                axis_features.append(float(np.sqrt(np.mean(axis_data ** 2))))
            if "peak" in self.stats:
                axis_features.append(float(np.max(np.abs(axis_data))))
            if "kurtosis" in self.stats:
                # Simple kurtosis proxy: excess kurtosis
                mean = np.mean(axis_data)
                std = np.std(axis_data)
                if std > self._eps:
                    fourth_moment = np.mean((axis_data - mean) ** 4)
                    kurt = (fourth_moment / (std ** 4)) - 3
                else:
                    kurt = 0.0
                axis_features.append(float(kurt))

            features.extend(axis_features)

        return np.array(features, dtype=np.float32)

    def normalise(self, feature: np.ndarray) -> np.ndarray:
        """Apply running z-score normalization if statistics exist; else return feature."""
        if self._count == 0:
            return np.asarray(feature, dtype=np.float32)
        mean, std = self._mean_std()
        return ((np.asarray(feature, dtype=np.float64) - mean) / (std + self._eps)).astype(
            np.float32
        )

