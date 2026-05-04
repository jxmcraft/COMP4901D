"""Generate synthetic IMU training data for testing."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from imu_pipeline import config


def generate_synthetic_imu(
    duration_sec: int = 120,
    sample_rate: int = config.SAMPLE_RATE_HZ,
    output_path: str | Path = "audio/imu_training/synthetic_normal.csv",
) -> None:
    """Generate synthetic normal IMU data.
    
    Args:
        duration_sec: Duration of data in seconds
        sample_rate: Sampling rate in Hz
        output_path: Where to save CSV
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_samples = duration_sec * sample_rate
    t = np.arange(n_samples) / sample_rate

    # Synthetic normal motion: low-frequency oscillations
    accel_x = 0.1 * np.sin(2 * np.pi * 0.5 * t) + 0.02 * np.random.randn(n_samples)
    accel_y = 0.1 * np.cos(2 * np.pi * 0.3 * t) + 0.02 * np.random.randn(n_samples)
    accel_z = 9.8 + 0.05 * np.sin(2 * np.pi * 0.2 * t) + 0.02 * np.random.randn(n_samples)

    gyro_x = 0.05 * np.sin(2 * np.pi * 0.4 * t) + 0.01 * np.random.randn(n_samples)
    gyro_y = 0.05 * np.cos(2 * np.pi * 0.3 * t) + 0.01 * np.random.randn(n_samples)
    gyro_z = 0.02 * np.sin(2 * np.pi * 0.1 * t) + 0.01 * np.random.randn(n_samples)

    data = np.column_stack([accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z])

    np.savetxt(output_path, data, delimiter=",", fmt="%.6f")
    print(f"✓ Generated {n_samples} IMU samples ({duration_sec} sec) -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic IMU training data")
    parser.add_argument("--duration", type=int, default=120, help="Duration in seconds")
    parser.add_argument("--rate", type=int, default=100, help="Sampling rate in Hz")
    parser.add_argument("--output", default="audio/imu_training/synthetic_normal.csv", help="Output file")

    args = parser.parse_args()
    generate_synthetic_imu(args.duration, args.rate, args.output)

