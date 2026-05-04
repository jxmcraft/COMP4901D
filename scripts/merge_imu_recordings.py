#!/usr/bin/env python3
"""
Merge IMU recordings from Android and prepare for training.

Usage:
    python scripts/merge_imu_recordings.py \
        --input ./imu_recordings/ \
        --output audio/imu_training/merged_data.csv

This script:
1. Finds all CSV files in the recordings directory
2. Merges them into a single training CSV
3. Removes the activity/session_id columns (not needed for training)
4. Sorts by timestamp
"""

import argparse
import pandas as pd
from pathlib import Path
import sys


def merge_recordings(input_dir, output_path, sort_by_timestamp=True):
    """Merge all IMU recording CSVs into a single training dataset.
    
    Args:
        input_dir: Directory containing recorded CSV files
        output_path: Output merged CSV file
        sort_by_timestamp: Sort by timestamp after merging
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    
    if not input_dir.exists():
        print(f"❌ Input directory not found: {input_dir}")
        return False
    
    # Find all CSV files
    csv_files = list(input_dir.glob("*.csv"))
    if not csv_files:
        print(f"❌ No CSV files found in {input_dir}")
        return False
    
    print(f"Found {len(csv_files)} recording files:")
    for f in sorted(csv_files):
        print(f"  • {f.name}")
    
    # Read and merge
    print("\nMerging...")
    dfs = []
    for csv_file in sorted(csv_files):
        try:
            df = pd.read_csv(csv_file)
            print(f"  ✓ {csv_file.name}: {len(df)} rows")
            dfs.append(df)
        except Exception as e:
            print(f"  ❌ Error reading {csv_file.name}: {e}")
            continue
    
    if not dfs:
        print("❌ No valid CSV files could be read")
        return False
    
    # Concatenate
    merged = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows merged: {len(merged)}")
    
    # Sort by timestamp if requested
    if sort_by_timestamp and 'timestamp_ms' in merged.columns:
        merged = merged.sort_values('timestamp_ms').reset_index(drop=True)
        print("✓ Sorted by timestamp")
    
    # Keep only IMU columns (drop activity, session_id)
    imu_columns = ['timestamp_ms', 'ax', 'ay', 'az', 'gx', 'gy', 'gz']
    if all(col in merged.columns for col in imu_columns):
        merged = merged[imu_columns]
        print("✓ Kept only IMU data columns")
    else:
        print("⚠ Warning: Not all expected columns found, keeping all")
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    
    print(f"\n✅ Merged data saved to: {output_path}")
    print(f"\nReady to train:")
    print(f"  $ PYTHONPATH=src python scripts/imu_train.py \\")
    print(f"      --input {output_path} \\")
    print(f"      --epochs 30 \\")
    print(f"      --device cuda")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Merge IMU recordings from Android for training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Merge recordings from phone (via adb pull)
  adb pull /sdcard/Android/data/com.anomaly.imu/files/imu_recordings ./
  python scripts/merge_imu_recordings.py --input ./imu_recordings --output audio/imu_training/all_normal.csv

  # Then train
  PYTHONPATH=src python scripts/imu_train.py --input audio/imu_training/all_normal.csv --epochs 30
        """,
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input directory with CSV recordings (from adb pull)",
    )
    parser.add_argument(
        "--output",
        default="audio/imu_training/merged_recordings.csv",
        help="Output merged CSV file",
    )
    parser.add_argument(
        "--sort",
        action="store_true",
        default=True,
        help="Sort by timestamp (default: yes)",
    )

    args = parser.parse_args()

    success = merge_recordings(args.input, args.output, args.sort)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

