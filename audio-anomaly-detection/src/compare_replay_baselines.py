"""Run AE and predictor replay on the same WAV; print side-by-side metrics."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from metrics_report import print_model_comparison_table, summarize_db

AUDIO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay one WAV through autoencoder and predictor pipelines and summarize SQLite metrics."
    )
    parser.add_argument("--file", type=str, required=True, help="Path to mono 16 kHz WAV.")
    parser.add_argument("--duration", type=int, default=30, help="Replay length in seconds (default: 30).")
    parser.add_argument(
        "--assume-all-normal",
        action="store_true",
        help="Pass through to metrics: empirical FAR hint if every window is treated as normal.",
    )
    args = parser.parse_args()

    if args.duration <= 0:
        raise SystemExit("--duration must be > 0")

    wav = Path(args.file)
    if not wav.is_file():
        raise SystemExit(f"WAV not found: {wav}")

    with tempfile.NamedTemporaryFile(suffix="_ae.db", delete=False) as f_ae:
        ae_db = f_ae.name
    with tempfile.NamedTemporaryFile(suffix="_pred.db", delete=False) as f_pred:
        pred_db = f_pred.name

    common = [
        "--file",
        str(wav),
        "--duration",
        str(args.duration),
        "--no-realtime",
        "--no-threshold-delta-log",
    ]

    ae_cmd = [
        sys.executable,
        str(AUDIO_ROOT / "src" / "replay_recording_realtime.py"),
        *common,
        "--db-path",
        ae_db,
    ]
    pred_cmd = [
        sys.executable,
        str(AUDIO_ROOT / "src" / "replay_recording_realtime_predictor.py"),
        *common,
        "--db-path",
        pred_db,
    ]

    print("Running autoencoder replay...", flush=True)
    subprocess.run(ae_cmd, cwd=str(AUDIO_ROOT), check=True)
    print("Running predictor replay...", flush=True)
    subprocess.run(pred_cmd, cwd=str(AUDIO_ROOT), check=True)

    ae_summary = summarize_db(ae_db, assume_all_normal=args.assume_all_normal)
    pred_summary = summarize_db(pred_db, assume_all_normal=args.assume_all_normal)

    print_model_comparison_table(ae_summary, pred_summary)

    Path(ae_db).unlink(missing_ok=True)
    Path(pred_db).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
