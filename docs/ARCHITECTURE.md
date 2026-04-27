# System Architecture

## High-Level Data Flow

Both pipelines follow the same conceptual pattern:

```
Capture → Features → Models → Threshold → Alert → Log
   ↓
   └─→ [Drift Detection] → [Adaptation] ↻
```

### Mel Pipeline (`src/mel_pipeline/`)

```mermaid
graph LR
    A[Microphone/WAV] -->|sounddevice/librosa| B[1s windows]
    B -->|librosa| C[Log-mel spectrogram]
    C -->|normalize| D[32-frame tensor]
    D -->|Conv2D AE| E{Reconstruction Error}
    E -->|score| F[AdaptiveThreshold]
    F -->|EMA smoothing| G{Alert?}
    G -->|yes| H[SQLite anomaly_logs]
    G -->|no| H
    H -->|rolling window| I[Threshold update]
    I -->|feedback| F
```

**Key Components:**
- `features.py` — Mel-spectrogram extraction, normalization
- `models/autoencoder.py` — Encoder/decoder conv layers
- `drift_monitor.py` — EMA adaptive threshold, no hard KS test
- `db_logger.py` — SQLite persistence + console alerts

### MFCC Pipeline (`src/mfcc_pipeline/`)

```mermaid
graph LR
    A[Microphone/WAV] -->|librosa| B[2s windows, 1s hop]
    B -->|MFCC + spectral| C[16-dim feature vector]
    C -->|running stats| D[Normalized vector]
    D -->|MLP AE| E{AE Error}
    D -->|GRU PEM| F{Prediction Error}
    E --> G[Scores]
    F --> G
    G -->|max score| H{Threshold}
    H -->|adaptive| I[Feature dist. check]
    I -->|KS test| J{Drift?}
    J -->|yes| K[Fine-tune models]
    K -->|reset| I
    J -->|no| L[SQLite logs]
    H -->|alert| L
```

**Key Components:**
- `feature_extractor.py` — MFCC, spectral stats, normalization
- `models.py` — MLP AE + GRU PEM (two baselines)
- `drift_detector.py` — KS test on feature norms
- `adaptation.py` — Fine-tune on recent windows
- `alert_manager.py` — Threshold logic
- `metrics_logger.py` — SQLite + performance tracking

## Component Responsibilities

| Layer | Mel Pipeline | MFCC Pipeline |
|-------|--------------|---------------|
| **Capture** | `record_data.py` + `sounddevice` | `audio_capture.py` + optional PyAudio |
| **Features** | `features.py` (mel → 32 frames) | `feature_extractor.py` (MFCC → 16 dims) |
| **Inference** | `train.py` / `pipeline.py` | `models.py` + `inference_engine.py` |
| **Threshold** | `drift_monitor.py` (EMA) | `alert_manager.py` (fixed/adaptive) |
| **Drift** | Continuous EMA update | `drift_detector.py` (KS + confirmation) |
| **Adaptation** | Automatic (no retraining) | `adaptation.py` (fine-tune on buffer) |
| **Logging** | `db_logger.py` | `metrics_logger.py` |
| **UI** | `mel_dashboard.py` (Streamlit) | `dashboard.py` (Streamlit) |

## Database Schema (Shared Concept)

Both use SQLite with similar tables:

**`anomaly_logs` / `inferences` table:**
```
timestamp          | anomaly_score | threshold | is_alert | processing_time_ms | run_mode
2026-04-27 10:05:32| 0.45         | 2.1      | 0        | 45                 | adaptive
2026-04-27 10:05:33| 3.2          | 2.1      | 1        | 42                 | adaptive
```

**`metrics` table** (periodic summaries):
```
timestamp       | throughput | p95_latency | alert_count | far_hint
2026-04-27 10:10| 1.0        | 52          | 3           | 0.18
```

**`drift_events` table** (MFCC pipeline only):
```
timestamp          | event_type  | ks_pvalue | models_retrained
2026-04-27 10:15:20| drift_detected| 0.001   | ae, pem
```

## Deployment Modes

### Live Microphone
- **Mel:** `python src/pipeline.py` — requires `sounddevice` + mic
- **MFCC:** `python -m src/mfcc_pipeline.main --mic` — requires PyAudio + mic

### Offline Replay (Recommended for testing)
- **Mel:** `python src/replay_recording_realtime.py --file data/anomalous/clip.wav --no-realtime`
- **MFCC:** `python -m src/mfcc_pipeline.main --wav file.wav`

### Wall-Clock Pacing (1 window = 1 second)
- **Mel:** `python src/pipeline.py --wall-clock`
- **MFCC:** `python -m src/mfcc_pipeline.main --wav file.wav --wall-clock`

## Drift Experiments

### Scenario: Adapt to Environment Change

**Environment A (training):**
```
data/normal/ ← Record quiet room sounds
train.py    ← Create model
```

**Environment B (test):**
```
data/anomalous/ ← Record noisy room/fan
replay_recording_realtime.py --duration 60 ← Run on Environment B audio
```

**Compare Adaptive vs Static:**
```
# Adaptive run (model adapts to the noise)
python src/replay_recording_realtime.py --file env_b.wav --db adaptive.db

# Static run (fixed thresholds, no adaptation)
python src/replay_recording_realtime.py --file env_b.wav --db static.db --freeze-after-calls 30

# Compare results
python src/metrics_report.py --db adaptive.db --compare-db static.db
```

**Expected outcome:**
- Adaptive: Lower FAR as it learns the new "normal"
- Static: Higher FAR initially, then stable (no learning)

## Testing Strategy

```
tests/
├── test_mel_pipeline.py
│   ├── test_mel_feature_extraction()
│   ├── test_autoencoder_training()
│   ├── test_adaptive_threshold()
│   └── test_db_logging()
├── test_mfcc_pipeline.py
│   ├── test_mfcc_feature_extraction()
│   ├── test_ae_and_pem_models()
│   ├── test_drift_detector()
│   └── test_adaptation()
├── fixtures/
│   ├── sample_audio.wav
│   └── test_data.json
└── conftest.py            # pytest configuration
```

**Running tests:**
```bash
pytest tests/
pytest tests/test_mel_pipeline.py -v
pytest --cov=src/mfcc_pipeline  # Coverage report
```

## Configuration Hierarchy

1. **Hard-coded defaults** in `config.py` (both stacks)
2. **CLI flags** override defaults (e.g., `--thr-window 200`)
3. **Environment variables** override CLI (e.g., `ANOMALY_MODEL_DIR`)

Example (mel pipeline):
```bash
# Use defaults
python src/pipeline.py

# Override threshold tuning
python src/pipeline.py --thr-z 1.2 --thr-quantile 0.92

# Override output DB
python src/pipeline.py --db custom.db
```

## Future Extensions

1. **ONNX Export** — Faster inference on Pi / edge devices
2. **IMU Modality** — Replace audio capture with accelerometer data
3. **Distributed Logging** — Send metrics to cloud (AWS/Azure)
4. **Online Learning** — Update model weights in real-time (beyond adaptive threshold)
5. **Model Ensembles** — Combine AE, PEM, and other baselines via voting

---

For specific code walkthroughs, see the individual stack READMEs:
- `src/mel_pipeline/README.md`
- `src/mfcc_pipeline/` main docstring in `main.py`
