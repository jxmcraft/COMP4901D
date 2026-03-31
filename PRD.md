# PRD: Real-Time Anomaly Monitoring for Streaming Audio with Drift Adaptation

## 1. Overview

Build a real-time anomaly detection pipeline for streaming **audio** (see **1.1 Scope**).

- **Unsupervised models:** Autoencoder (AE) + Prediction-error Model (PEM).
- **Drift detection:** KS test on feature distribution + performance monitoring (estimated false positive rate).
- **Adaptation:** When drift is confirmed, trigger online fine-tuning of the degraded model(s).
- **Metrics:** Throughput, detection latency, false alarm rate (FAR) – logged to SQLite and displayed in console.
- **Hardware:** Initially runs on MacBook (simulated stream from pre-recorded files); later portable to Raspberry Pi with USB microphone.

### 1.1 Scope vs course brief

The course project description allows **Audio or IMU**. This PRD narrows to **audio only** (USB microphone / WAV files), which satisfies the end-to-end streaming and evaluation requirements for that modality.

### 1.2 Optional background papers

The course lists CACTUS (MobiSys 2024), FlexNN (MobiCom 2024), Uirapuru (MobiCom 2025), and ARIA (MobiSys 2025). They concern **efficient on-device inference, tiling/actuation, and heterogeneous accelerators**—**conceptual background only** for this project. Core algorithms here follow standard AE / prediction-error anomaly detection plus statistical drift tests; citations live in documentation, not as mandatory code paths.

## 2. Requirements

### 2.1 Functional

**Audio input**

- **Development mode:** read audio from pre-recorded WAV files (simulate streaming with sliding windows).
- **Production mode:** live capture via PyAudio (USB microphone).

**Feature extraction**

- Per 2-second window (16 kHz), compute 13 MFCCs + spectral centroid + spectral rolloff + zero-crossing rate → 16-dim vector.
- Normalise using running mean/std (**updated only on windows with no active alert** and after optional burn-in—shared statistics across models).

**Two unsupervised models**

- **Autoencoder (AE):** MLP with bottleneck.
- **Prediction-error Model (PEM):** GRU predicting next feature vector.
- Both trained offline on a “normal” segment of the dataset (first few minutes).

**Anomaly detection**

- Anomaly score = reconstruction error (AE) or prediction error (PEM).
- Adaptive threshold = mean + 3×std of last 100 scores (per model).
- Alert if either model’s score > its threshold.

**Drift detection & adaptation**

- **KS test:** Compare reference batch (first `KS_WINDOW_SIZE` windows after each reference reset) vs. recent test batch (latest `KS_WINDOW_SIZE` windows). If p-value < 0.05 on an aggregated statistic (implementation: e.g. L2 norm per window, 2-sample KS) → statistical drift signal.
- **Performance monitoring:** After KS signals drift, the next `PERF_MON_WINDOW` windows are **assumed ground-truth normal** for diagnostic purposes. Count **would-fire** alerts (score > threshold) per model **without** writing to the `alerts` table or emitting user-facing notifications during this window. If a model’s would-fire rate > `FPR_THRESH` → **degraded**.
- **Drift confirmation:** Drift is confirmed only when both (a) KS signals distribution change and (b) at least one model is degraded.
- **Adaptation:** On drift confirmation, fine-tune the degraded model(s) using the **normal buffer** (feature vectors collected during the performance-monitoring window). Then reset adaptive **threshold** buffers for affected models; reset **reference** windows for KS per PRD §7.

**Logging**

- SQLite tables: `inferences`, `alerts`, `drift_events`, `metrics` (see **§3.3**).

**Metrics**

- Throughput (windows/sec), detection latency (seconds), FAR (alerts per minute per model, computed from **logged** alerts only).
- Metrics logged every 10 seconds and printed to console.

### 2.2 Non-functional

- **Real-time:** inference latency < window step (1 second).
- **Memory footprint** < 1 GB.
- **Modular Python** code with type hints and docstrings.

## 3. Architecture & data flow

### 3.1 Runtime order (authoritative)

Per window iteration:

1. **Audio capture** → sliding window (2 s, step 1 s).
2. **Feature extraction** → 16-dim vector, running normalisation.
3. **Inference engine** → AE + PEM scores.
4. **Drift detector** → update with features; after KS suspicion, consume **would-alert** flags for performance monitoring; on **confirmed** drift, signal adaptation (does not replace step 5—alerts still computed for logging unless suppressed).
5. **Alert manager** → update thresholds; if **not** in performance-monitoring suppression window, log inferences/alerts to SQLite.
6. **Adaptation** (when drift confirmed) → fine-tune degraded models, reset threshold buffers and KS reference, reset normalisation if configured.
7. **Metrics logger** → aggregate throughput, latency, FAR; every 10 s print and write `metrics` row.

The diagram below is **logical** grouping; runtime order follows **§3.1**.

```text
[Pre-recorded File / PyAudio]
         │
         ▼
┌─────────────────┐
│ Audio Capture   │ → sliding windows (2s, step 1s)
└─────────────────┘
         │
         ▼
┌─────────────────┐
│ Feature Extract │ → 16-dim vector, running normalisation
└─────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Inference Engine                │
│ - Autoencoder → reconstruction  │
│ - Prediction Model → prediction │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Drift Detector                  │
│ - KS test (statistical drift)   │
│ - Performance monitoring (FPR)  │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Adaptation Module               │
│ - Fine-tune degraded models     │
│ - Reset reference windows       │
└─────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Alert Manager                   │
│ - Adaptive thresholds           │
│ - Raise alerts, log to SQLite   │
└─────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│ Metrics Logger                  │
│ - Throughput, latency, FAR      │
│ - Console + SQLite              │
└─────────────────────────────────┘
```

### 3.2 Dependencies

Shipped as [`requirements.txt`](requirements.txt): `torch`, `numpy`, `scipy`, `librosa`, `soundfile` (audio I/O for librosa), `pyaudio` optional for microphone mode; `sqlite3` is stdlib.

### 3.3 SQLite schema

| Table | Columns |
|-------|---------|
| `inferences` | `id` INTEGER PK, `window_id` INTEGER, `ts` REAL, `ae_score` REAL, `pem_score` REAL, `ae_threshold` REAL, `pem_threshold` REAL, `ae_alert` INTEGER, `pem_alert` INTEGER |
| `alerts` | `id` INTEGER PK, `window_id` INTEGER, `ts` REAL, `model_name` TEXT, `score` REAL, `threshold` REAL |
| `drift_events` | `id` INTEGER PK, `ts` REAL, `ks_stat` REAL, `ks_p` REAL, `affected_models` TEXT, `action` TEXT |
| `metrics` | `id` INTEGER PK, `ts` REAL, `throughput_wps` REAL, `latency_s` REAL, `far_ae_per_min` REAL, `far_pem_per_min` REAL |

## 4. Module specifications

**Module: `config.py`** — define all hyperparameters:

```python
# Audio
SAMPLE_RATE = 16000
WINDOW_SEC = 2
STEP_SEC = 1
CHUNK = 1024

# Features
N_MFCC = 13
SPECTRAL_FEATURES = ['centroid', 'rolloff', 'zcr']  # adds 3 features

# Models
AE_INPUT_DIM = 16
AE_HIDDEN_DIMS = [32, 16, 32]
PEM_INPUT_DIM = 16
PEM_HIDDEN_DIM = 32
PEM_NUM_LAYERS = 2
PEM_HISTORY = 10

# Drift detection
KS_WINDOW_SIZE = 100           # windows for reference/test
KS_P_THRESH = 0.05
PERF_MON_WINDOW = 50           # windows assumed normal after KS signal
FPR_THRESH = 0.05              # 5% alert rate → degraded

# Adaptation
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 1e-4
NORMAL_BUFFER_SIZE = 500

# Thresholding
THRESH_WINDOW = 100
THRESH_SIGMA = 3.0

# Logging
DB_PATH = "anomaly_monitor.db"
```

**Module: `audio_capture.py`** — class `AudioCapture`: `__init__(file_path=None, use_mic=False)`; `start()`; `get_window()` returns next window (numpy array).

**Module: `feature_extractor.py`** — class `FeatureExtractor`: `extract(window)`; `update_norm(feature)`; `reset_norm()`; librosa + scipy/numpy.

**Module: `models.py`** — `Autoencoder`, `PredictionModel`, `train_autoencoder`, `train_prediction_model`, `save_model`, `load_model`.

**Module: `inference_engine.py`** — class `InferenceEngine`: `compute_scores(feature_vec)` → `(ae_score, pem_score)`; `reset_history()`.

**Module: `drift_detector.py`** — class `DriftDetector`: `update(feature_vec)`, `is_drift_detected()`, `consume_drift_event()`, `get_degraded_models()`, `get_normal_buffer()`, `should_suppress_alerts()`, `record_would_alert(would_ae, would_pem)`, `tick_perf_mon()`, `reset_after_adaptation()`, state for KS + perf mon + confirmation.

**Module: `adaptation.py`** — class `Adaptation`: `fine_tune_model(model_name)`, coordinate threshold/reference resets with orchestrator.

**Module: `alert_manager.py`** — class `AlertManager`: `process(...)`, `log_*` methods; respects suppression flag from drift detector.

**Module: `metrics_logger.py`** — class `MetricsLogger`: rolling throughput/latency/FAR; `log_metrics()` every 10 s.

**Module: `main.py`** — orchestrates loop; CLI flag **baseline** vs **adaptive**; graceful shutdown.

## 5. Data flow & evaluation

### 5.1 Development (no microphone)

Use UrbanSound8K or DCASE; simulate streaming from files; optional drift by concatenating contrasting scenes.

### 5.2 Baseline vs adaptive

- **Static baseline:** fixed thresholds from initial normal data; no drift detection/adaptation.
- **Adaptive:** full pipeline. Compare FAR, detection latency, throughput.

### 5.3 Metrics reporting

Console every 10 seconds:

```text
[Time] Throughput: X.XX win/s | Latency: X.XX s | FAR (AE): X.XX /min | FAR (PEM): X.XX /min
```

## 6. Implementation notes

- **Language:** Python 3.10+.
- **Style:** type hints, docstrings, PEP 8.
- **Testing:** simple script runs a sample WAV end-to-end without crashes.
- **ONNX:** optional; not required.

## 7. Clarifications

- **Retraining vs fine-tuning:** fine-tuning only.
- **After drift confirmation:** reset adaptive threshold buffers for affected models.
- **Normalisation:** single shared feature-level statistics.

## 8. Resolved questions

Fine-tuning; threshold reset on confirmation; shared normalisation—as above.

## 9. User guide (non-normative)

For a **tutorial**, **terminology glossary**, and alignment with the course **project description** and evaluation tiers, see [TUTORIAL.md](TUTORIAL.md). The same content is available inside the **Streamlit** app (**Tutorial** tab), which also supports **in-browser microphone recording** for training (`streamlit run anomaly_monitor/dashboard.py`).
