#!/usr/bin/env python3
"""Quick export of trained PEM to mobile-ready format.

Usage:
    python scripts/imu_export_model.py \\
        --model saved_models/imu/pem.pt \\
        --norm-stats saved_models/imu/norm_stats.npz \\
        --output saved_models/imu
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imu_pipeline.model_export import (
    export_config_metadata,
    export_normalization_stats,
    export_pem_to_torchscript,
)
from imu_pipeline.models import PredictionModel


def main():
    parser = argparse.ArgumentParser(description="Export PEM to mobile format")
    parser.add_argument("--model", required=True, help="Path to trained PEM .pt file")
    parser.add_argument("--norm-stats", help="Path to normalization stats .npz file")
    parser.add_argument("--output", default="saved_models/imu", help="Output directory")
    parser.add_argument("--feature-dim", type=int, default=30, help="Feature dimension")
    parser.add_argument("--history-len", type=int, default=10, help="PEM history length")
    parser.add_argument("--threshold-sigma", type=float, default=2.5, help="Threshold sigma")

    args = parser.parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load and export model
    print(f"Loading PEM from {args.model}...")
    pem = PredictionModel(input_dim=args.feature_dim)
    state = torch.load(args.model, map_location="cpu")
    pem.load_state_dict(state)
    print("✓ PEM loaded")

    print("Exporting to TorchScript...")
    export_pem_to_torchscript(pem, args.feature_dim, args.history_len, output_dir / "pem_scripted.pt")

    # Export normalization stats if available
    if args.norm_stats and Path(args.norm_stats).exists():
        import numpy as np

        print(f"Exporting normalization stats from {args.norm_stats}...")
        z = np.load(args.norm_stats)
        export_normalization_stats(z["sum"] / z["count"], np.sqrt(z["sum_sq"] / z["count"] - (z["sum"] / z["count"]) ** 2), output_dir / "norm_stats.json")

    # Export config
    print("Exporting config metadata...")
    export_config_metadata(args.feature_dim, args.history_len, args.threshold_sigma, output_dir / "config.json")

    print(f"\n✓ Export complete! Files ready for mobile:")
    print(f"  {output_dir / 'pem_scripted.pt'}")
    print(f"  {output_dir / 'norm_stats.json'}")
    print(f"  {output_dir / 'config.json'}")


if __name__ == "__main__":
    main()

