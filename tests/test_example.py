"""Example test suite to demonstrate testing structure."""
import pytest


def test_placeholder():
    """Placeholder test to verify test suite works."""
    assert 1 + 1 == 2


@pytest.mark.skip(reason="Waiting for implementation")
def test_mel_feature_extraction():
    """Test mel-spectrogram feature extraction."""
    pass


@pytest.mark.skip(reason="Waiting for implementation")
def test_mfcc_feature_extraction():
    """Test MFCC feature extraction."""
    pass


@pytest.mark.skip(reason="Waiting for implementation")
def test_adaptive_threshold_logic():
    """Test adaptive threshold behavior."""
    pass


@pytest.mark.skip(reason="Waiting for implementation")
def test_drift_detection():
    """Test KS drift detection."""
    pass
