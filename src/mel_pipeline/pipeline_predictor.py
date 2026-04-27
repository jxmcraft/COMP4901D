import argparse
import queue
import time

import sounddevice as sd
import torch
import torch.nn as nn

from cli_threshold import DEFAULT_PREDICTOR, adaptive_threshold_from_args, register_threshold_argument_group
from db_logger import DBLogger
from drift_monitor import AdaptiveThreshold
from features import extract_mel_spectrogram, pad_or_truncate_spectrogram
from models.predictor import MelFramePredictor

# --- Configuration ---
SAMPLE_RATE = 16000
CHUNK_DURATION = 1.0
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
SCORE_SCALE = 1000.0

# Thread-safe queue to hold audio chunks
audio_queue = queue.Queue()


def audio_callback(indata, frames, time_info, status) -> None:
    if status:
        print(status, flush=True)
    audio_queue.put(indata.copy()[:, 0])


def load_predictor_model(device: torch.device) -> MelFramePredictor | None:
    """Load trained predictor weights, returning None if unavailable."""
    model = MelFramePredictor().to(device)
    try:
        model.load_state_dict(torch.load("saved_models/mel/predictor.pth", map_location=device))
        model.eval()
        print("Predictor model loaded successfully.")
        return model
    except FileNotFoundError:
        print("ERROR: saved_models/mel/predictor.pth not found. Please run train_predictor.py first.")
        return None


def _infer_run_mode(
    fixed_threshold: float | None,
    freeze_after_calls: int | None,
    run_mode: str | None,
) -> str:
    if run_mode is not None:
        return run_mode
    if fixed_threshold is not None:
        return "static_fixed"
    if freeze_after_calls is not None:
        return "static_frozen"
    return "adaptive"


def run_pipeline(
    db_path: str = "logs_predictor.db",
    fixed_threshold: float | None = None,
    freeze_after_calls: int | None = None,
    run_mode: str | None = None,
    log_material_moves: bool = True,
    drift_monitor: AdaptiveThreshold | None = None,
) -> None:
    print("Loading Real-Time Prediction-Error Pipeline...")

    device = torch.device("cpu")

    model = load_predictor_model(device)
    if model is None:
        return

    mode = _infer_run_mode(fixed_threshold, freeze_after_calls, run_mode)
    if mode == "adaptive":
        print(
            "Drift handling: automatic adaptive thresholding from accepted-normal score history "
            "(no manual recalibration per window).",
            flush=True,
        )

    criterion = nn.MSELoss()

    if drift_monitor is None:
        drift_monitor = AdaptiveThreshold(
            window_size=50,
            z_multiplier=1.5,
            min_history=6,
            ema_alpha=0.45,
            quantile_guard=0.95,
            fixed_threshold=fixed_threshold,
            freeze_after_calls=freeze_after_calls,
            log_material_moves=log_material_moves,
        )
    db = DBLogger(db_path)

    print("Starting audio capture... Press Ctrl+C to stop.")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=CHUNK_SAMPLES,
        callback=audio_callback,
    ):
        try:
            while True:
                chunk = audio_queue.get()
                start_time = time.time()

                mel_spec = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)

                seq = torch.tensor(mel_spec.T, dtype=torch.float32, device=device)
                x_seq = seq[:-1].unsqueeze(0)
                y_true = seq[1:].unsqueeze(0)

                with torch.no_grad():
                    y_pred = model(x_seq)
                    raw_score = criterion(y_pred, y_true).item()
                    anomaly_score = raw_score * SCORE_SCALE

                is_anomaly, current_threshold = drift_monitor.update_and_check(anomaly_score)

                processing_time_ms = (time.time() - start_time) * 1000
                db.log_event(anomaly_score, current_threshold, is_anomaly, processing_time_ms, run_mode=mode)

                if not is_anomaly:
                    print(
                        f"Normal | Score: {anomaly_score:.3f} | "
                        f"Thresh: {current_threshold:.3f} | Latency: {processing_time_ms:.1f}ms"
                    )

        except KeyboardInterrupt:
            print("\nPipeline stopped by user. Cleaning up...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live mic prediction-error anomaly pipeline.")
    parser.add_argument("--db", type=str, default="logs_predictor.db", help="SQLite path for anomaly_logs.")
    static = parser.add_mutually_exclusive_group()
    static.add_argument(
        "--fixed-threshold",
        type=float,
        default=None,
        help="Non-adaptive: constant threshold for scoring.",
    )
    static.add_argument(
        "--freeze-after-calls",
        type=int,
        default=None,
        metavar="N",
        help="Adaptive warmup for N windows, then freeze threshold (static-frozen baseline).",
    )
    parser.add_argument(
        "--run-mode",
        type=str,
        default=None,
        choices=("adaptive", "static_fixed", "static_frozen"),
        help="Override run_mode stored in SQLite (default: inferred).",
    )
    parser.add_argument(
        "--no-threshold-delta-log",
        action="store_true",
        help="Disable [threshold] material move log lines.",
    )
    register_threshold_argument_group(parser, DEFAULT_PREDICTOR)
    args = parser.parse_args()
    log_moves = not args.no_threshold_delta_log
    drift_monitor = adaptive_threshold_from_args(
        args,
        fixed_threshold=args.fixed_threshold,
        freeze_after_calls=args.freeze_after_calls,
        log_material_moves=log_moves,
    )
    run_pipeline(
        db_path=args.db,
        fixed_threshold=args.fixed_threshold,
        freeze_after_calls=args.freeze_after_calls,
        run_mode=args.run_mode,
        log_material_moves=log_moves,
        drift_monitor=drift_monitor,
    )
