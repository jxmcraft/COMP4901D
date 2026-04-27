import argparse
import glob
import os
import time

import librosa
import torch
import torch.nn as nn

from cli_threshold import DEFAULT_AUTOENCODER, adaptive_threshold_from_args, register_threshold_argument_group
from db_logger import DBLogger
from drift_monitor import AdaptiveThreshold
from features import extract_mel_spectrogram, pad_or_truncate_spectrogram
from models.autoencoder import ConvAutoencoder

SAMPLE_RATE = 16000
CHUNK_DURATION = 1.0
SCORE_SCALE = 1000.0
SENSITIVITY_Z_MULTIPLIER = 1.0
SENSITIVITY_QUANTILE_GUARD = 0.90


def resolve_input_file(explicit_path: str | None, folder: str) -> str:
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Input file not found: {explicit_path}")
        return explicit_path

    candidates = glob.glob(os.path.join(folder, "*.wav"))
    if not candidates:
        raise FileNotFoundError(f"No .wav files found in {folder}")
    return max(candidates, key=os.path.getmtime)


def run_replay(
    input_file: str,
    duration_seconds: int,
    realtime: bool,
    db_path: str,
    fixed_threshold: float | None = None,
    freeze_after_calls: int | None = None,
    run_mode: str | None = None,
    log_material_moves: bool = True,
    drift_monitor: AdaptiveThreshold | None = None,
) -> None:
    chunk_samples = int(SAMPLE_RATE * CHUNK_DURATION)
    total_samples = duration_seconds * SAMPLE_RATE

    print("Loading Autoencoder Replay Pipeline...")

    model = ConvAutoencoder()
    model.load_state_dict(torch.load("saved_models/mel/autoencoder.pth", map_location="cpu"))
    model.eval()
    criterion = nn.MSELoss()

    if run_mode is None:
        if fixed_threshold is not None:
            run_mode = "static_fixed"
        elif freeze_after_calls is not None:
            run_mode = "static_frozen"
        else:
            run_mode = "adaptive"

    if drift_monitor is None:
        drift_monitor = AdaptiveThreshold(
            window_size=50,
            z_multiplier=SENSITIVITY_Z_MULTIPLIER,
            min_history=6,
            ema_alpha=0.45,
            quantile_guard=SENSITIVITY_QUANTILE_GUARD,
            fixed_threshold=fixed_threshold,
            freeze_after_calls=freeze_after_calls,
            log_material_moves=log_material_moves,
        )
    db = DBLogger(db_path)

    y, _ = librosa.load(input_file, sr=SAMPLE_RATE)

    # Clamp to requested replay duration and pad if the clip is short.
    y = y[:total_samples]
    if len(y) < total_samples:
        y = torch.nn.functional.pad(torch.tensor(y), (0, total_samples - len(y))).numpy()

    total_chunks = duration_seconds

    print(f"Input file: {input_file}")
    print(f"Replay duration: {duration_seconds}s ({total_chunks} chunks)")
    if realtime:
        print("Replaying in real time... Press Ctrl+C to stop.")
    else:
        print("Replaying without real-time delay...")

    try:
        for i in range(total_chunks):
            start_idx = i * chunk_samples
            end_idx = start_idx + chunk_samples
            chunk = y[start_idx:end_idx]

            start_time = time.time()

            mel_spec = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
            mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)

            tensor_input = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                reconstructed = model(tensor_input)
                raw_score = criterion(reconstructed, tensor_input).item()
                anomaly_score = raw_score * SCORE_SCALE

            is_anomaly, current_threshold = drift_monitor.update_and_check(anomaly_score)

            processing_time_ms = (time.time() - start_time) * 1000
            db.log_event(anomaly_score, current_threshold, is_anomaly, processing_time_ms, run_mode=run_mode)

            if not is_anomaly:
                print(
                    f"Chunk {i + 1:02d}/{total_chunks:02d} | "
                    f"Normal | Score: {anomaly_score:.3f} | "
                    f"Thresh: {current_threshold:.3f} | "
                    f"Latency: {processing_time_ms:.1f}ms"
                )

            if realtime:
                sleep_time = CHUNK_DURATION - (time.time() - start_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nReplay stopped by user.")

    print("Replay finished.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a recorded anomaly clip into the autoencoder pipeline in real time."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to the WAV file to replay. Defaults to latest file in audio/testing_audio.",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Replay duration in seconds (default: 30).",
    )
    parser.add_argument(
        "--input-folder",
        type=str,
        default="audio/testing_audio",
        help="Folder used when --file is not provided (default: audio/testing_audio).",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Disable real-time delays between chunks (useful for quick verification).",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="logs_replay_autoencoder.db",
        help="SQLite file for replay logs (default: logs_replay_autoencoder.db).",
    )
    static = parser.add_mutually_exclusive_group()
    static.add_argument(
        "--fixed-threshold",
        type=float,
        default=None,
        help="Non-adaptive mode: compare scores against this constant threshold.",
    )
    static.add_argument(
        "--freeze-after-calls",
        type=int,
        default=None,
        metavar="N",
        help="Warm up adaptive threshold for N chunks, then freeze (static-frozen baseline).",
    )
    parser.add_argument(
        "--run-mode",
        type=str,
        default=None,
        choices=("adaptive", "static_fixed", "static_frozen"),
        help="Override run_mode written to SQLite (default: inferred from static flags).",
    )
    parser.add_argument(
        "--no-threshold-delta-log",
        action="store_true",
        help="Disable [threshold] material move lines to stderr.",
    )
    register_threshold_argument_group(parser, DEFAULT_AUTOENCODER)

    args = parser.parse_args()

    if args.duration <= 0:
        raise ValueError("--duration must be > 0")

    input_file = resolve_input_file(args.file, args.input_folder)
    log_moves = not args.no_threshold_delta_log
    drift_monitor = adaptive_threshold_from_args(
        args,
        fixed_threshold=args.fixed_threshold,
        freeze_after_calls=args.freeze_after_calls,
        log_material_moves=log_moves,
    )
    run_replay(
        input_file=input_file,
        duration_seconds=args.duration,
        realtime=not args.no_realtime,
        db_path=args.db_path,
        fixed_threshold=args.fixed_threshold,
        freeze_after_calls=args.freeze_after_calls,
        run_mode=args.run_mode,
        log_material_moves=log_moves,
        drift_monitor=drift_monitor,
    )


if __name__ == "__main__":
    main()
