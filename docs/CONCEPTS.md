# Concepts & Learning Guide

A quick guide to the frameworks, vocabulary, and hands-on learning path for this project.

## 1. Key Frameworks & Libraries

### Audio Processing
- **librosa** — Feature extraction (mel-spectrograms, MFCC, spectral stats)
- **sounddevice** — Real-time microphone capture (cross-platform)
- **soundfile** — WAV file I/O

### Deep Learning
- **PyTorch** — Model training and inference
  - `torch.nn` — Layer definitions (Conv2D, LSTM, Linear)
  - `torch.optim` — Optimizers (Adam, SGD)
  - `nn.MSELoss` — Reconstruction error loss
- **torchaudio** — Optional: PyTorch-native audio loading

### Statistics & Drift Detection
- **scipy.stats** — KS test (`ks_2samp`), normality tests
- **numpy** — Array operations, running statistics

### UI & Logging
- **Streamlit** — Interactive dashboards (real-time metric display)
- **SQLite3** — Lightweight database (logging anomaly scores, alerts, latency)
- **pandas** — Data manipulation and export (CSV reports)

### Testing
- **pytest** — Unit tests and integration tests
- **pytest-cov** — Code coverage reports

## 2. Core Concepts & Vocabulary

### Autoencoder (AE)
**What:** Neural network that learns to compress and reconstruct normal data.  
**How:** Encoder → latent representation → Decoder  
**Use:** Reconstruction error = anomaly score (high error = anomaly)  
**Both stacks:** Mel uses Conv2D AE; MFCC uses MLP AE

### Prediction-Error Model (PEM)
**What:** Neural network predicting the next feature vector.  
**How:** GRU/LSTM with history → predict next frame  
**Use:** Prediction error = second anomaly score (independent baseline)  
**Both stacks:** Only MFCC uses this; mel uses LSTM predictor as optional variant

### Feature Extraction
- **Mel-spectrogram** — Log-compressed frequency representation (mel scale) — good for audio perception
- **MFCC** — Mel-frequency cepstral coefficients — compact, human-like acoustic features (13 dims typical)

### Drift
**Definition:** Distribution shift in the input signal (e.g., environment change from quiet room → noisy cafe)  
**Detection methods:**
  - **Kolmogorov-Smirnov (KS) test** — Statistical test comparing feature distributions
  - **Exponential Moving Average (EMA)** — Smooth trend tracking of scores/thresholds
**Response:** Adapt threshold or fine-tune model on recent "normal" windows

### Adaptive Threshold
**Concept:** Threshold for declaring an anomaly, updated continuously based on recent normal scores  
**Formula (EMA):** `threshold_new = (1 - alpha) * threshold_old + alpha * target_threshold`  
**Benefit:** Automatically adjusts to environment changes without manual retraining

### Static Baseline
**Concept:** Fixed threshold, never updates (control experiment)  
**Use:** Compare adaptive vs static to prove adaptation provides benefit

### False Alarm Rate (FAR)
**Definition:** Number of false alerts per minute during normal operation  
**Goal:** Minimize FAR while maintaining high true positive rate  
**Trade-off:** Lower threshold = more detections (higher TP but also higher FP)

## 3. System Data Flow (High Level)

```
Capture → Features → Inference → Threshold → Alert?
   ↓                                ↓
   +── Continuous streaming ────────+
                                    ↓
                            Drift Detection
                                    ↓
                            Adaptation (if drift detected)
                                    ↓
                            Logging (SQLite) → Visualization (Streamlit)
```

## 4. Mel Pipeline vs MFCC Pipeline

| Aspect | Mel | MFCC |
|--------|-----|------|
| **Features** | Log-mel spectrograms (2D) | MFCC + spectral stats (1D) |
| **Model 1** | Conv2D Autoencoder | MLP Autoencoder |
| **Model 2** | LSTM Predictor | GRU PEM |
| **Drift Detection** | EMA threshold smoothing | KS statistical test |
| **Adaptation** | Automatic threshold EMA | Fine-tune on buffer |
| **UI** | `mel_dashboard.py` | `dashboard.py` (Streamlit) |
| **Best For** | Production, Pi | Research, detailed analysis |
| **Complexity** | Lower | Higher |

## 5. Running a Drift Experiment

### Setup Phase
1. Record quiet room audio (120s) → `audio/training_audio/`
2. Train models: `python src/train.py` & `python src/train_predictor.py`
3. Record noisy room audio (60s) → `audio/testing_audio/` (or create synthetic noise)

### Testing Phase
**Adaptive run:**
```bash
python src/replay_recording_realtime.py --file audio/testing_audio/noisy.wav --db adaptive.db --duration 60
```

**Static run (control):**
```bash
python src/replay_recording_realtime.py --file audio/testing_audio/noisy.wav --db static.db --duration 60 --freeze-after-calls 30
```

### Analysis Phase
```bash
python src/metrics_report.py --db adaptive.db --compare-db static.db
streamlit run src/mel_dashboard.py  # Load both DBs in UI
```

### Expected Results
- **Adaptive:** Lower FAR after initial burst (system learned the new "normal")
- **Static:** Stable high FAR (no learning)
- **Throughput/Latency:** Should remain similar

## 6. Hands-On Learning Path (Recommended Order)

### Week 1: Understand & Setup
1. **Read:** [GETTING_STARTED.md](GETTING_STARTED.md) (30 min)
2. **Read:** This document (20 min)
3. **Do:** Run `python scripts/run_sample.py` (5 min)
4. **Do:** Record 30s of audio, train mel pipeline (10 min)
5. **Do:** Run live detection or replay (5 min)

### Week 2: Architecture & Code
1. **Read:** [ARCHITECTURE.md](ARCHITECTURE.md) (30 min)
2. **Skim:** `src/mel_pipeline/train.py` — understand model loading
3. **Skim:** `src/mel_pipeline/pipeline.py` — understand inference loop
4. **Skim:** `src/mel_pipeline/drift_monitor.py` — understand threshold logic
5. **Read:** `src/mel_pipeline/models/autoencoder.py` — model architecture

### Week 3: Drift Experiment
1. **Read:** Drift experiments section (this page)
2. **Do:** Run the full drift experiment workflow (60 min)
3. **Analyze:** Compare adaptive vs static metrics (20 min)
4. **Do:** Screenshot Streamlit dashboard (5 min)

### Week 4: Polish & Submission
1. **Read:** [PRD.md](PRD.md) § 6 (submission checklist) (10 min)
2. **Verify:** All checklist items completed
3. **Document:** Write report with screenshots, metrics, commands
4. **Test:** Verify both pipelines run end-to-end (20 min)

## 7. Common Terminology

| Term | Meaning |
|------|---------|
| **Window** | Fixed-length segment of audio (1–2 seconds) |
| **Hop** | Overlap between consecutive windows (50% typical) |
| **Feature vector** | Compressed representation (mel-spec or MFCC) |
| **Latency** | Time from audio capture to anomaly decision (ms) |
| **Throughput** | Windows processed per second |
| **Threshold** | Score cutoff for anomaly alert |
| **Adaptive** | Threshold updates automatically |
| **Static** | Threshold fixed (no adaptation) |
| **Ground truth** | Known labels (normal vs anomalous) |
| **False positive (FP)** | Normal classified as anomaly |
| **True positive (TP)** | Anomaly correctly detected |
| **Precision** | TP / (TP + FP) — accuracy of alerts |
| **Recall** | TP / (TP + FN) — completeness of detection |

## 8. Debugging Tips

### Model training fails
- Check audio files exist in expected folder
- Verify audio is mono, 16 kHz sample rate
- Check train.py path to data (should use config.py)

### Inference is slow
- Check batch size (reduce if GPU OOM)
- Profile with `cProfile` to find bottleneck
- Consider ONNX export for faster inference (future)

### Threshold too sensitive or insensitive
- Run with `--thr-z` flag to adjust sensitivity
- Use Streamlit dashboard to visualize threshold over time
- Compare scores during normal vs anomalous periods

### Drift detection not triggering
- Check KS p-value threshold (default 0.05)
- Verify feature distribution actually changed
- Increase number of windows before KS test (reduce false positives)

---

For step-by-step workflows, see [GETTING_STARTED.md](GETTING_STARTED.md).  
For system design details, see [ARCHITECTURE.md](ARCHITECTURE.md).
