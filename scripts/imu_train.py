#!/usr/bin/env python3
"""Train PEM model on IMU data and export for mobile deployment.

Usage:
    python scripts/imu_train.py \\
        --input audio/imu_training/normal_data.csv \\
        --output saved_models/imu/ \\
        --epochs 30 \\
        --device cuda
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imu_pipeline import config
from imu_pipeline.data_loader import load_and_window_imu
from imu_pipeline.feature_extractor import FeatureExtractor
from imu_pipeline.models import PredictionModel, load_model, save_model, train_prediction_model
from imu_pipeline.model_export import (
    export_config_metadata,
    export_normalization_stats,
    export_pem_to_torchscript,
)


def _save_norm(path: Path, ex: FeatureExtractor) -> None:
    """Save feature normalization statistics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if ex._sum is None or ex._sum_sq is None:
        np.savez(path, sum=np.array([]), sum_sq=np.array([]), count=0)
        return
    np.savez(
        path,
        sum=ex._sum,
        sum_sq=ex._sum_sq,
        count=ex._count,
    )


def _load_norm(path: Path, ex: FeatureExtractor) -> None:
    """Load feature normalization statistics."""
    if not path.exists():
        return
    z = np.load(path, allow_pickle=False)
    if int(z["count"]) == 0:
        ex.reset_norm()
        return
    ex._sum = z["sum"].astype(np.float64).copy()
    ex._sum_sq = z["sum_sq"].astype(np.float64).copy()
    ex._count = int(z["count"])


def main():
    parser = argparse.ArgumentParser(
        description="Train PEM on IMU data and export for mobile.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on raw IMU CSV
  python scripts/imu_train.py --input audio/imu_training/normal_data.csv --epochs 30

  # Train and export to specific output directory
  python scripts/imu_train.py --input data.csv --output ./models --epochs 40 --device cuda
        """,
    )
    parser.add_argument("--input", required=True, help="Path to IMU training CSV")
    parser.add_argument("--output", default="saved_models/imu", help="Output directory for models")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device")
    parser.add_argument("--force-train", action="store_true", help="Force retrain even if model exists")
    parser.add_argument("--skip-rows", type=int, default=0, help="CSV header rows to skip")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pem_path = output_dir / "pem.pt"
    norm_path = output_dir / "norm_stats.npz"

    device = torch.device(args.device)

    # Load IMU data and create windows
    print(f"Loading IMU data from {input_path}...")
    raw, windows = load_and_window_imu(
        input_path,
        window_size=config.SAMPLES_PER_WINDOW,
        step_size=config.SAMPLES_PER_STEP,
        skip_rows=args.skip_rows,
    )
    print(f"  Raw shape: {raw.shape}")
    print(f"  Windows shape: {windows.shape}")

    # Extract features
    print("Extracting features...")
    extractor = FeatureExtractor()
    features_raw = []
    for window in windows:
        feat = extractor.extract(window)
        features_raw.append(feat)
    features_raw = np.stack(features_raw, axis=0)
    print(f"  Raw features shape: {features_raw.shape}")

    # Normalize features
    print("Normalizing features...")
    for feat in features_raw:
        extractor.update_norm(feat)
    features_norm = np.stack([extractor.normalise(feat) for feat in features_raw], axis=0)
    print(f"  Normalized features shape: {features_norm.shape}")

    # Train or load PEM
    pem = PredictionModel(input_dim=config.PEM_INPUT_DIM)

    if pem_path.exists() and not args.force_train:
        print(f"Loading existing PEM from {pem_path}...")
        load_model(pem, pem_path, device)
    else:
        print(f"Training PEM for {args.epochs} epochs...")
        train_prediction_model(
            pem,
            features_norm,
            history=config.PEM_HISTORY,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            device=device,
        )
        print("Saving PEM...")
        save_model(pem, pem_path)

    # Save normalization stats
    print(f"Saving normalization stats to {norm_path}...")
    _save_norm(norm_path, extractor)

    # Export to TorchScript
    print(f"Exporting to TorchScript...")
    pem_scripted_path = output_dir / "pem_scripted.pt"
    export_pem_to_torchscript(pem, config.PEM_INPUT_DIM, config.PEM_HISTORY, pem_scripted_path)

    # Export normalization stats as JSON
    print("Exporting normalization stats as JSON...")
    mean, std = extractor._mean_std()
    export_normalization_stats(mean, std, output_dir / "norm_stats.json")

    # Export config metadata
    print("Exporting config metadata...")
    export_config_metadata(
        config.PEM_INPUT_DIM,
        config.PEM_HISTORY,
        config.THRESHOLD_SIGMA,
        output_dir / "config.json",
    )

    print(f"\n✓ All artifacts exported to {output_dir}")
    print(f"  - pem.pt (standard PyTorch)")
    print(f"  - pem_scripted.pt (TorchScript for mobile)")
    print(f"  - norm_stats.npz (Python numpy)")
    print(f"  - norm_stats.json (for mobile)")
    print(f"  - config.json (configuration)")


if __name__ == "__main__":
    main()

