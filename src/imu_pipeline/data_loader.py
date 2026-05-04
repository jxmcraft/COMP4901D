"""Load and preprocess IMU data from CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def load_imu_csv(
    csv_path: str | Path,
    columns: Optional[list[str]] = None,
    skip_rows: int = 0,
) -> np.ndarray:
    """Load raw IMU data from CSV file.
    
    Args:
        csv_path: Path to CSV file
        columns: Column names to extract; default is all numeric columns
        skip_rows: Number of header rows to skip
    
    Returns:
        Array of shape (N, n_cols) with IMU data.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    data = np.genfromtxt(csv_path, delimiter=",", skip_header=skip_rows)
    
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    return data.astype(np.float32)


def create_windows(
    data: np.ndarray,
    window_size: int,
    step_size: int,
) -> np.ndarray:
    """Create sliding windows from sequential IMU data.
    
    Args:
        data: Array of shape (N, n_channels)
        window_size: Size of each window
        step_size: Stride between windows
    
    Returns:
        Array of shape (n_windows, window_size, n_channels).
    """
    n_samples = data.shape[0]
    n_windows = (n_samples - window_size) // step_size + 1
    
    windows = []
    for i in range(n_windows):
        start = i * step_size
        end = start + window_size
        windows.append(data[start:end])
    
    return np.stack(windows, axis=0)


def load_and_window_imu(
    csv_path: str | Path,
    window_size: int,
    step_size: int,
    skip_rows: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load raw IMU CSV and create sliding windows.
    
    Args:
        csv_path: Path to CSV file
        window_size: Samples per window
        step_size: Stride between windows
        skip_rows: CSV header rows to skip
    
    Returns:
        Tuple of (raw_data, windows):
        - raw_data: shape (N, n_channels)
        - windows: shape (n_windows, window_size, n_channels)
    """
    raw = load_imu_csv(csv_path, skip_rows=skip_rows)
    windows = create_windows(raw, window_size, step_size)
    return raw, windows

