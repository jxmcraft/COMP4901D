"""Export PEM model to TorchScript for on-device mobile inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from imu_pipeline.models import PredictionModel


def export_pem_to_torchscript(
    pem_model: PredictionModel,
    feature_dim: int,
    history_len: int,
    output_path: str | Path,
) -> None:
    """Export PEM to TorchScript for PyTorch Mobile.
    
    Args:
        pem_model: Trained PredictionModel instance
        feature_dim: Number of features (input dimension)
        history_len: PEM history window length
        output_path: Where to save .pt file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create example input (batch_size=1, seq_len=history_len, dim=feature_dim)
    example_input = torch.randn(1, history_len, feature_dim)

    # Trace the model
    pem_model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(pem_model, example_input)

    # Save TorchScript model
    traced.save(str(output_path))
    print(f"✓ PEM model exported to {output_path}")


def export_normalization_stats(
    mean: np.ndarray,
    std: np.ndarray,
    output_path: str | Path,
) -> None:
    """Export feature normalization statistics as JSON for mobile.
    
    Args:
        mean: Mean vector (shape: feature_dim)
        std: Std vector (shape: feature_dim)
        output_path: Where to save .json file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats_dict = {
        "mean": mean.tolist() if isinstance(mean, np.ndarray) else mean,
        "std": std.tolist() if isinstance(std, np.ndarray) else std,
        "feature_dim": len(mean),
    }

    with open(output_path, "w") as f:
        json.dump(stats_dict, f, indent=2)

    print(f"✓ Normalization stats exported to {output_path}")


def export_config_metadata(
    feature_dim: int,
    history_len: int,
    threshold_sigma: float,
    output_path: str | Path,
) -> None:
    """Export model configuration metadata for mobile.
    
    Args:
        feature_dim: Feature dimension
        history_len: PEM history length
        threshold_sigma: Z-score threshold multiplier
        output_path: Where to save .json file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = {
        "feature_dim": feature_dim,
        "history_len": history_len,
        "threshold_sigma": threshold_sigma,
        "sample_rate_hz": 100,
        "model_type": "pem",
        "export_version": "1.0",
    }

    with open(output_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"✓ Config metadata exported to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export PEM model to TorchScript")
    parser.add_argument("--model", required=True, help="Path to trained PEM .pt file")
    parser.add_argument("--norm-stats", help="Path to normalization stats .npz file")
    parser.add_argument("--output-dir", default="saved_models/imu", help="Output directory")
    parser.add_argument("--feature-dim", type=int, default=30, help="Feature dimension")
    parser.add_argument("--history-len", type=int, default=10, help="PEM history length")
    parser.add_argument("--threshold-sigma", type=float, default=2.5, help="Threshold sigma")

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and export model
    pem = PredictionModel(input_dim=args.feature_dim)
    state = torch.load(args.model, map_location="cpu")
    pem.load_state_dict(state)
    export_pem_to_torchscript(pem, args.feature_dim, args.history_len, output_dir / "pem_scripted.pt")

    # Export normalization stats if available
    if args.norm_stats and Path(args.norm_stats).exists():
        z = np.load(args.norm_stats)
        export_normalization_stats(z["mean"], z["std"], output_dir / "norm_stats.json")

    # Export config
    export_config_metadata(args.feature_dim, args.history_len, args.threshold_sigma, output_dir / "config.json")

