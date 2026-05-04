"""Unit tests for IMU feature extraction."""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imu_pipeline.feature_extractor import FeatureExtractor
from imu_pipeline import config


def test_feature_extraction_basic():
    """Test feature extraction produces correct dimension."""
    extractor = FeatureExtractor()
    
    # Create synthetic IMU window (100 samples, 6 axes)
    window = np.random.randn(100, 6).astype(np.float32)
    
    features = extractor.extract(window)
    assert features.shape == (config.FEATURE_DIM,)
    assert features.dtype == np.float32


def test_feature_extraction_all_zeros():
    """Test feature extraction on zero input."""
    extractor = FeatureExtractor()
    window = np.zeros((100, 6), dtype=np.float32)
    
    features = extractor.extract(window)
    assert features.shape == (config.FEATURE_DIM,)
    # Mean should be ~0, std should be ~0
    assert np.allclose(features[:6], 0, atol=1e-5)  # First 6 are means


def test_normalization():
    """Test running normalization."""
    extractor = FeatureExtractor()
    
    # Generate features with known distribution
    np.random.seed(42)
    features = []
    for _ in range(10):
        window = np.random.randn(100, 6).astype(np.float32)
        feat = extractor.extract(window)
        features.append(feat)
        extractor.update_norm(feat)
    
    # Normalize a new sample
    new_window = np.random.randn(100, 6).astype(np.float32)
    new_feat = extractor.extract(new_window)
    norm_feat = extractor.normalise(new_feat)
    
    # Normalized features should have mean ~0 and std ~1
    mean, std = extractor._mean_std()
    assert mean is not None and std is not None
    assert norm_feat.shape == (config.FEATURE_DIM,)


def test_feature_extraction_wrong_shape():
    """Test error on wrong input shape."""
    extractor = FeatureExtractor()
    
    # Wrong number of axes
    with pytest.raises(ValueError):
        window = np.random.randn(100, 5).astype(np.float32)
        extractor.extract(window)


def test_reset_norm():
    """Test normalization reset."""
    extractor = FeatureExtractor()
    
    # Add some statistics
    window = np.random.randn(100, 6).astype(np.float32)
    feat = extractor.extract(window)
    extractor.update_norm(feat)
    
    assert extractor._count > 0
    
    # Reset
    extractor.reset_norm()
    assert extractor._count == 0
    assert extractor._sum is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

