import sounddevice as sd
import torch
import torch.nn as nn
import time
import queue

from models.autoencoder import ConvAutoencoder
from features import extract_mel_spectrogram, pad_or_truncate_spectrogram
from drift_monitor import AdaptiveThreshold
from db_logger import DBLogger

# --- Configuration ---
SAMPLE_RATE = 16000
CHUNK_DURATION = 1.0  # seconds
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)
SCORE_SCALE = 1000.0
SENSITIVITY_Z_MULTIPLIER = 1.0
SENSITIVITY_QUANTILE_GUARD = 0.90

# Thread-safe queue to hold audio chunks
audio_queue = queue.Queue()


def audio_callback(indata, frames, time_info, status) -> None:
    """Push incoming mono chunks from sounddevice callback thread to queue."""
    if status:
        print(status, flush=True)
    audio_queue.put(indata.copy()[:, 0])


def load_autoencoder_model(device: torch.device) -> ConvAutoencoder | None:
    """Load trained autoencoder weights, returning None if not found."""
    model = ConvAutoencoder().to(device)
    try:
        model.load_state_dict(torch.load("weights/autoencoder.pth", map_location=device))
        model.eval()
        print("Model loaded successfully.")
        return model
    except FileNotFoundError:
        print("ERROR: weights/autoencoder.pth not found. Please run train.py first.")
        return None


def build_drift_monitor() -> AdaptiveThreshold:
    return AdaptiveThreshold(
        window_size=50,
        z_multiplier=SENSITIVITY_Z_MULTIPLIER,
        min_history=6,
        ema_alpha=0.45,
        quantile_guard=SENSITIVITY_QUANTILE_GUARD,
    )


def run_pipeline() -> None:
    print("Loading Real-Time Anomaly Pipeline...")

    # Real-time flow uses single chunks and is usually CPU-friendly.
    device = torch.device("cpu")
    model = load_autoencoder_model(device)
    if model is None:
        return

    criterion = nn.MSELoss()
    drift_monitor = build_drift_monitor()
    db = DBLogger("logs.db")

    print("Starting audio capture... Press Ctrl+C to stop.")

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=CHUNK_SAMPLES, callback=audio_callback):
        try:
            while True:
                chunk = audio_queue.get()
                start_time = time.time()

                mel_spec = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)

                tensor_input = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

                with torch.no_grad():
                    reconstructed = model(tensor_input)
                    raw_score = criterion(reconstructed, tensor_input).item()
                    anomaly_score = raw_score * SCORE_SCALE

                is_anomaly, current_threshold = drift_monitor.update_and_check(anomaly_score)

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
