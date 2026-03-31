import queue
import time

import sounddevice as sd
import torch
import torch.nn as nn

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


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, flush=True)
    audio_queue.put(indata.copy()[:, 0])


def run_pipeline():
    print("Loading Real-Time Prediction-Error Pipeline...")

    device = torch.device("cpu")

    # 1. Load Model
    model = MelFramePredictor().to(device)
    try:
        model.load_state_dict(torch.load("weights/predictor.pth", map_location=device))
        model.eval()
        print("Predictor model loaded successfully.")
    except FileNotFoundError:
        print("ERROR: weights/predictor.pth not found. Please run train_predictor.py first.")
        return

    criterion = nn.MSELoss()

    # 2. Init Modules
    drift_monitor = AdaptiveThreshold(
        window_size=50,
        z_multiplier=1.5,
        min_history=6,
        ema_alpha=0.45,
        quantile_guard=0.95,
    )
    db = DBLogger("logs_predictor.db")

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

                # --- Stage 1: Feature Extraction ---
                mel_spec = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)

                # mel_spec: [n_mels, time_frames] -> seq: [time_frames, n_mels]
                seq = torch.tensor(mel_spec.T, dtype=torch.float32, device=device)
                x_seq = seq[:-1].unsqueeze(0)
                y_true = seq[1:].unsqueeze(0)

                # --- Stage 2: Prediction Inference ---
                with torch.no_grad():
                    y_pred = model(x_seq)
                    raw_score = criterion(y_pred, y_true).item()
                    anomaly_score = raw_score * SCORE_SCALE

                # --- Stage 3: Drift Adaptation & Alerting ---
                is_anomaly, current_threshold = drift_monitor.update_and_check(anomaly_score)

                # --- Stage 4: Logging ---
                processing_time_ms = (time.time() - start_time) * 1000
                db.log_event(anomaly_score, current_threshold, is_anomaly, processing_time_ms)

                if not is_anomaly:
                    print(
                        f"Normal | Score: {anomaly_score:.3f} | "
                        f"Thresh: {current_threshold:.3f} | Latency: {processing_time_ms:.1f}ms"
                    )

        except KeyboardInterrupt:
            print("\nPipeline stopped by user. Cleaning up...")


if __name__ == "__main__":
    run_pipeline()
