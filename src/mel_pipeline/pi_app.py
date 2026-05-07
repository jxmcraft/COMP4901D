"""Minimal Raspberry Pi anomaly monitor (terminal-only).

Core functionality only:
- continuous microphone monitoring
- autoencoder inference
- adaptive thresholding
- anomaly alerts in real time
- SQLite logging for reports

Start: run the script
Stop: press Ctrl+C
"""

from __future__ import annotations

import argparse
import queue
import time
from pathlib import Path

import sounddevice as sd
import torch
import torch.nn as nn

from db_logger import DBLogger
from drift_monitor import AdaptiveThreshold
from features import extract_mel_spectrogram, pad_or_truncate_spectrogram
from models import ConvAutoencoder

SAMPLE_RATE = 16000
CHUNK_SAMPLES = SAMPLE_RATE
SCORE_SCALE = 1000.0


def _load_model(model_path: str) -> ConvAutoencoder:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(str(path), map_location="cpu"))
    model.eval()
    return model


def run_monitor(model_path: str, db_path: str, print_every: int) -> None:
    model = _load_model(model_path)
    logger = DBLogger(db_path)
    threshold = AdaptiveThreshold(
        window_size=50,
        z_multiplier=1.0,
        min_history=6,
        ema_alpha=0.45,
        quantile_guard=0.90,
        log_material_moves=False,
    )
    criterion = nn.MSELoss()
    audio_q: queue.Queue = queue.Queue()

    windows = 0
    alerts = 0
    start_t = time.time()

    def audio_callback(indata, frames, time_info, status) -> None:
        if status:
            print(f"[audio] {status}", flush=True)
        audio_q.put(indata.copy()[:, 0])

    print("Starting lightweight anomaly monitor...")
    print(f"Model: {model_path}")
    print(f"DB log: {db_path}")
    print("Press Ctrl+C to stop.")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=CHUNK_SAMPLES,
        callback=audio_callback,
    ):
        try:
            while True:
                chunk = audio_q.get()
                t0 = time.perf_counter()

                mel = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
                mel = pad_or_truncate_spectrogram(mel, fixed_width=32)
                x = torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

                with torch.no_grad():
                    score = criterion(model(x), x).item() * SCORE_SCALE

                is_alert, thr = threshold.update_and_check(score)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                logger.log_event(score, thr, is_alert, latency_ms, run_mode="adaptive")

                windows += 1
                if is_alert:
                    alerts += 1
                    print(
                        f"[ALERT] score={score:.3f} thr={thr:.3f} "
                        f"lat={latency_ms:.1f}ms windows={windows} alerts={alerts}",
                        flush=True,
                    )
                elif windows % max(1, print_every) == 0:
                    print(
                        f"[OK] score={score:.3f} thr={thr:.3f} "
                        f"lat={latency_ms:.1f}ms windows={windows} alerts={alerts}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            elapsed = max(1e-9, time.time() - start_t)
            print("\nStopped by user.")
            print(
                f"Summary: windows={windows}, alerts={alerts}, "
                f"alert_rate={alerts / max(1, windows):.3%}, "
                f"avg_windows_per_sec={windows / elapsed:.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal Raspberry Pi anomaly monitor.")
    parser.add_argument(
        "--model",
        default="saved_models/mel/autoencoder.pth",
        help="Path to trained autoencoder weights.",
    )
    parser.add_argument(
        "--db",
        default="anomaly_logs.db",
        help="SQLite log file path.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=5,
        help="Print [OK] status line every N non-alert windows.",
    )
    args = parser.parse_args()

    run_monitor(args.model, args.db, args.print_every)


if __name__ == "__main__":
    main()
