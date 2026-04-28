"""Tests for the MFCC online update manager."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mfcc_pipeline.models import Autoencoder, PredictionModel
from mfcc_pipeline.online_updates import OnlineUpdateConfig, OnlineUpdateManager


def _snapshot_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _state_changed(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> bool:
    return any(not torch.equal(before[name], after[name]) for name in before)


def test_online_updates_change_both_models() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    ae = Autoencoder()
    pem = PredictionModel()
    config = OnlineUpdateConfig(
        enabled=True,
        buffer_size=32,
        min_buffer_size=12,
        score_window=32,
        update_every_windows=12,
        update_every_seconds=0.0,
        learning_rate=1e-2,
        ae_epochs=1,
        pem_epochs=1,
        batch_size=4,
        safe_sigma=10.0,
        warmup_samples=12,
        batch_trigger_size=12,
        trigger_on_drift=False,
        update_mode="inline",
    )
    manager = OnlineUpdateManager(ae, pem, device="cpu", config_=config)

    ae_before = _snapshot_state_dict(ae)
    pem_before = _snapshot_state_dict(pem)

    updated = False
    for index in range(12):
        feature = np.full(16, float(index) / 10.0, dtype=np.float32)
        updated = manager.observe(
            feature,
            ae_score=0.0,
            pem_score=0.0,
            safe_sample=True,
        )

    assert updated
    assert _state_changed(ae_before, ae.state_dict())
    assert _state_changed(pem_before, pem.state_dict())
