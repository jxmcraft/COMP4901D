"""Unit tests for IMU inference and thresholding."""

import numpy as np
import pytest
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imu_pipeline.inference_engine import InferenceEngine
from imu_pipeline.adaptive_threshold import AdaptiveThreshold
from imu_pipeline.models import PredictionModel
from imu_pipeline import config


def test_inference_engine_warmup():
    """Test inference engine warmup phase."""
    pem = PredictionModel(input_dim=config.PEM_INPUT_DIM)
    engine = InferenceEngine(pem, device="cpu", history_len=config.PEM_HISTORY)
    
    # During warmup, should return L2 norm proxy
    feat = np.random.randn(config.PEM_INPUT_DIM).astype(np.float32)
    score = engine.compute_score(feat)
    
    assert isinstance(score, float)
    assert score >= 0
    assert len(engine._history) == 1


def test_inference_engine_full_window():
    """Test inference engine with full history."""
    pem = PredictionModel(input_dim=config.PEM_INPUT_DIM)
    engine = InferenceEngine(pem, device="cpu", history_len=config.PEM_HISTORY)
    
    # Fill history
    for _ in range(config.PEM_HISTORY):
        feat = np.random.randn(config.PEM_INPUT_DIM).astype(np.float32)
        engine.compute_score(feat)
    
    assert len(engine._history) == config.PEM_HISTORY
    
    # Compute score with full history
    feat = np.random.randn(config.PEM_INPUT_DIM).astype(np.float32)
    score = engine.compute_score(feat)
    
    assert isinstance(score, float)
    assert score >= 0


def test_inference_engine_reset():
    """Test inference engine history reset."""
    pem = PredictionModel(input_dim=config.PEM_INPUT_DIM)
    engine = InferenceEngine(pem)
    
    # Add history
    for _ in range(5):
        feat = np.random.randn(config.PEM_INPUT_DIM).astype(np.float32)
        engine.compute_score(feat)
    
    assert len(engine._history) == 5
    
    # Reset
    engine.reset_history()
    assert len(engine._history) == 0


def test_adaptive_threshold_basic():
    """Test adaptive threshold computation."""
    threshold = AdaptiveThreshold(window_size=10, sigma=2.5, warmup_samples=5)
    
    # During warmup
    for i in range(5):
        threshold.update(float(i))
    
    thresh = threshold.get_threshold()
    assert thresh == float("inf")  # Still in warmup
    
    # After warmup
    for i in range(5, 15):
        threshold.update(float(i))
    
    thresh = threshold.get_threshold()
    assert thresh < float("inf")
    assert isinstance(thresh, float)


def test_adaptive_threshold_anomaly_detection():
    """Test anomaly detection with adaptive threshold."""
    threshold = AdaptiveThreshold(window_size=100, sigma=2.5, warmup_samples=10)
    
    # Add normal scores (mean ~1.0, std ~0.1)
    np.random.seed(42)
    for _ in range(50):
        score = np.random.normal(1.0, 0.1)
        threshold.update(float(score))
    
    # Normal score
    normal_score = 1.1
    assert not threshold.is_anomaly(normal_score)
    threshold.update(normal_score)
    
    # Anomalous score
    anomaly_score = 5.0
    assert threshold.is_anomaly(anomaly_score)
    threshold.update(anomaly_score)


def test_adaptive_threshold_stats():
    """Test statistics computation."""
    threshold = AdaptiveThreshold(window_size=10, sigma=2.5)
    
    # No stats initially
    mean, std = threshold.get_stats()
    assert mean is None and std is None
    
    # Add some scores
    for i in range(5):
        threshold.update(float(i))
    
    mean, std = threshold.get_stats()
    assert mean is not None and std is not None
    assert mean == np.mean([0, 1, 2, 3, 4])
    assert std == np.std([0, 1, 2, 3, 4])


def test_adaptive_threshold_reset():
    """Test threshold reset."""
    threshold = AdaptiveThreshold()
    
    # Add scores
    for i in range(10):
        threshold.update(float(i))
    
    assert threshold._samples_seen == 10
    assert len(threshold._window) == 10
    
    # Reset
    threshold.reset()
    assert threshold._samples_seen == 0
    assert len(threshold._window) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

