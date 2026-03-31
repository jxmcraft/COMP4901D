import sounddevice as sd
import numpy as np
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

# Thread-safe queue to hold audio chunks
audio_queue = queue.Queue()

def audio_callback(indata, frames, time, status):
    """
    This is called by sounddevice for each chunk of audio captured.
    It runs in a separate thread.
    """
    if status:
        print(status, flush=True)
    # We copy the data and put it in the queue for the main thread to process.
    audio_queue.put(indata.copy()[:, 0]) # Take channel 0

def run_pipeline():
    print("Loading Real-Time Anomaly Pipeline...")
    
    device = torch.device("cpu") # Real-time usually faster on CPU unless using large batches
    
    # 1. Load Model
    model = ConvAutoencoder().to(device)
    try:
        model.load_state_dict(torch.load('weights/autoencoder.pth', map_location=device))
        model.eval()
        print("Model loaded successfully.")
    except FileNotFoundError:
        print("ERROR: weights/autoencoder.pth not found. Please run train.py first.")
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
    db = DBLogger('logs.db')
    
    print("Starting audio capture... Press Ctrl+C to stop.")
    
    # 3. Start Streaming
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=CHUNK_SAMPLES, callback=audio_callback):
        try:
            while True:
                # Wait for minimum 1 second of audio to appear in the queue
                chunk = audio_queue.get() 
                
                start_time = time.time()
                
                # --- Pipeline Stage 1: Feature Extraction ---
                mel_spec = extract_mel_spectrogram(chunk, sr=SAMPLE_RATE)
                mel_spec = pad_or_truncate_spectrogram(mel_spec, fixed_width=32)
                
                # Convert to shape [Batch=1, Channel=1, Mels=64, Time=32]
                tensor_input = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
                
                # --- Pipeline Stage 2: Inference ---
                with torch.no_grad():
                    reconstructed = model(tensor_input)
                    # The loss is the Reconstruction Error == Anomaly Score
                    raw_score = criterion(reconstructed, tensor_input).item()
                    anomaly_score = raw_score * SCORE_SCALE
                
                # --- Pipeline Stage 3: Drift Adaptation & Alerting ---
                is_anomaly, current_threshold = drift_monitor.update_and_check(anomaly_score)
                
                # --- Pipeline Stage 4: Logging ---
                processing_time_ms = (time.time() - start_time) * 1000
                db.log_event(anomaly_score, current_threshold, is_anomaly, processing_time_ms)
                
                # Print subtle heartbeat
                if not is_anomaly:
                    print(
                        f"Normal | Score: {anomaly_score:.3f} | "
                        f"Thresh: {current_threshold:.3f} | Latency: {processing_time_ms:.1f}ms"
                    )

        except KeyboardInterrupt:
            print("\nPipeline stopped by user. Cleaning up...")

if __name__ == "__main__":
    run_pipeline()
