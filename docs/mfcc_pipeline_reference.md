# MFCC Pipeline Reference

Detailed reference for the MFCC anomaly detection pipeline (`src/mfcc_pipeline/`).

## Architecture Overview

The MFCC pipeline uses MFCC features combined with two independent anomaly detectors: an autoencoder (AE) and a GRU-based prediction-error model (PEM).

```
Microphone / WAV
    ↓
[Audio Capture] — 2-second windows, 1-second hop
    ↓
[Feature Extraction] — MFCC (13 dims) + spectral stats
    ↓
[Normalization] — Running mean/std
    ↓
├─→ [MLP Autoencoder] → reconstruction error
├─→ [GRU PEM] → prediction error
    ↓
[Alert Manager] — Compare against adaptive threshold
    ↓
[Drift Detector] — KS test on feature norms
    ↓
[Adaptation] — Fine-tune models if drift detected
    ↓
[Online Updates] — Optional incremental updates from safe live windows
    ↓
[Metrics Logger] — SQLite + Streamlit dashboard
```

## Directory Structure

```
src/mfcc_pipeline/
├── __init__.py                  # Package marker
├── main.py                      # Entry point; argparse CLI
├── config.py                    # Hyperparameters & paths
├── models.py                    # MLP AE + GRU PEM definitions
├── feature_extractor.py         # MFCC extraction, normalization
├── inference_engine.py          # Model loading & scoring
├── audio_capture.py             # Microphone capture (optional PyAudio)
├── alert_manager.py             # Threshold & alert logic
├── drift_detector.py            # KS statistical test
├── adaptation.py                # Fine-tuning on recent buffer
├── metrics_logger.py            # SQLite logging
├── dashboard.py                 # Streamlit interactive UI
├── main.py                      # CLI entry
├── models/
│   └── (subdirectory for trained model files)
└── data/
    └── (subdirectory for training/test audio)
```

## Typical Workflow

### 1. Record Training Data

```bash
cd src/mfcc_pipeline

# Record 120 seconds of "normal" audio from a USB mic
python -c "
import sounddevice as sd
import soundfile as sf
import numpy as np

print('Recording 120 seconds...')
audio = sd.rec(int(120 * 16000), samplerate=16000, channels=1, dtype='int16')
sd.wait()
print('Done. Saving...')
sf.write('normal_baseline.wav', audio.astype('float32') / 32768, 16000)
print('Saved to normal_baseline.wav')
"
```

### 2. Train Models

From project root:

```bash
PYTHONPATH=src python -m mfcc_pipeline.main \
  --wav src/mfcc_pipeline/normal_baseline.wav \
  --model-dir saved_models/mfcc \
  --force-train
```

**Expected output:**
- `saved_models/mfcc/ae.pt` — trained autoencoder weights
- `saved_models/mfcc/pem.pt` — trained GRU PEM weights
- `saved_models/mfcc/norm.npz` — feature normalization stats
- `anomaly_monitor.db` — training metrics

### 3. Run Live Detection (Optional)

Requires PyAudio + USB microphone:

```bash
PYTHONPATH=src python -m mfcc_pipeline.main \
  --mic \
  --model-dir saved_models/mfcc \
  --max-windows 1000
```

Press Ctrl+C to stop.

### 4. Run Offline Replay (Recommended for Testing)

```bash
PYTHONPATH=src python -m mfcc_pipeline.main \
  --wav noisy_test.wav \
  --model-dir saved_models/mfcc \
  --db test_run.db
```

**Options:**
- `--max-windows N` — Stop after N windows (useful for quick tests)
- `--force-train` — Retrain from scratch (ignores existing models)
- `--device cuda` or `--device cpu` — Choose compute device
- `--wall-clock` — Pace output to 1 window per second (for real-time feel)

### 5. View Metrics

```bash
# Inline metrics summary
sqlite3 saved_models/mfcc.db "SELECT COUNT(*), SUM(is_alert) FROM inferences;"

# Detailed metrics report (if implemented)
python -c "
import sqlite3
conn = sqlite3.connect('anomaly_monitor.db')
df = pandas.read_sql_query('SELECT * FROM inferences LIMIT 10', conn)
print(df)
conn.close()
"
```

### 6. Interactive Dashboard

```bash
streamlit run src/mfcc_pipeline/dashboard.py
```

Open browser to `http://localhost:8501`.

**Dashboard tabs:**
- **Overview** — KPIs (throughput, latency, FAR, alert count)
- **Time Series** — Anomaly scores over time, threshold history
- **Drift Events** — KS test results, adaptation triggers
- **Configure** — Load different model/DB files, tweak thresholds

## Configuration (config.py)

Key hyperparameters:

```python
# Audio
SAMPLE_RATE = 16000
WINDOW_SEC = 2
STEP_SEC = 1

# Features
N_MFCC = 13
SPECTRAL_FEATURES = ("centroid", "rolloff", "zcr")  # Additional stats

# Models
AE_INPUT_DIM = 16  # N_MFCC + len(SPECTRAL_FEATURES)
AE_HIDDEN_DIMS = (32, 16, 32)  # Bottleneck architecture
PEM_INPUT_DIM = 16
PEM_HIDDEN_DIM = 32
PEM_NUM_LAYERS = 2
PEM_HISTORY = 10  # Lookback for GRU

# Drift Detection
KS_WINDOW_SIZE = 100  # Min windows before KS test
KS_P_THRESH = 0.05  # Significance threshold

# Adaptation
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 1e-4
NORMAL_BUFFER_SIZE = 500  # Windows to fine-tune on

# Thresholding
THRESH_WINDOW = 100  # Rolling window for threshold update
THRESH_SIGMA = 3.0  # Std deviation multiplier

# Logging
DB_PATH = "anomaly_monitor.db"
TRAINING_DATA_DIR = "audio/training_audio"
```

## CLI Arguments (via argparse in main.py)

### Input Selection
- `--mic` — Capture from microphone (requires PyAudio)
- `--wav <file>` — Use pre-recorded WAV file (recommended)

### Model & Directories
- `--model-dir <path>` — Directory for saved models (default: `saved_models/mfcc`)
- `--db <path>` — SQLite database path (default: `anomaly_monitor.db`)

### Behavior
- `--force-train` — Train from scratch (ignore existing models)
- `--max-windows N` — Stop after N windows (useful for testing)
- `--wall-clock` — Pace output to real-time (1 window/sec)
- `--device <cpu|cuda>` — Compute device

### Adaptation
- `--threshold-adaptation` / `--no-threshold-adaptation` — Toggle the rolling adaptive thresholds in the alert manager
- `--online-updates` / `--no-online-updates` — Toggle independent incremental updates for the AE and PEM
- `--online-update-mode inline|batch` — Update immediately or queue a batch for later flushing
- `--online-update-every-windows N` — Schedule updates every N live windows
- `--online-update-every-seconds N` — Schedule updates every N seconds
- `--online-update-learning-rate LR` — Fine-tuning step size for online updates

### Thresholding
- `--thr-fixed <float>` — Use fixed threshold (disables adaptation)
- `--thr-quantile <float>` — High quantile for threshold smoothing (default: 0.95)
- `--thr-z <float>` — Std dev multiplier (default: 2.0)

## Database Schema

### `inferences` Table
Logged every window:

```sql
CREATE TABLE inferences (
    timestamp TEXT,
    ae_error REAL,
    pem_error REAL,
    max_error REAL,  -- max(ae_error, pem_error)
    threshold REAL,
    is_alert INTEGER,
    latency_ms REAL,
    run_mode TEXT  -- 'adaptive', 'static', etc.
);
```

### `drift_events` Table
Logged when KS test triggers:

```sql
CREATE TABLE drift_events (
    timestamp TEXT,
    ks_stat REAL,
    ks_p REAL,
    affected_models TEXT,  -- 'ae,pem' or specific model
    action TEXT  -- 'fine_tune', 'reset_threshold', etc.
);
```

### `metrics` Table
Periodic summaries (every 50 windows):

```sql
CREATE TABLE metrics (
    timestamp TEXT,
    throughput_win_sec REAL,
    p95_latency_ms REAL,
    alert_count INTEGER,
    far_per_min REAL,  -- False alarm rate (estimated)
    ae_mean_error REAL,
    pem_mean_error REAL
);
```

## Drift Experiments

### Scenario: Train on Quiet, Test on Noisy

1. **Record quiet baseline (120s)** → `quiet.wav`
2. **Train models:** `python -m mfcc_pipeline.main --wav quiet.wav --force-train`
3. **Record noisy test (60s)** → `noisy.wav`
4. **Adaptive run:** `python -m mfcc_pipeline.main --wav noisy.wav --db adaptive.db`
5. **Static run:** `python -m mfcc_pipeline.main --wav noisy.wav --db static.db --thr-fixed 0.5`
6. **Compare:** Load both DBs in Streamlit dashboard

**Expected Results:**
- Adaptive: FAR drops after initial spike (system adapts to new "normal")
- Static: Sustained high FAR (no adaptation)
- Drift event logged in `drift_events` table

## Fine-Tuning & Adaptation

When drift is detected:

1. **Collect recent normal windows** — buffer of 500 windows
2. **Fine-tune AE + PEM** — 5 epochs, low learning rate (1e-4)
3. **Reset feature statistics** — recalculate running mean/std
4. **Update threshold** — recalibrate based on new baseline
5. **Log event** — record in `drift_events` table

**Note:** Fine-tuning preserves old weights via low LR and small epochs—designed to adapt, not catastrophically forget.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: mfcc_pipeline` | Ensure `PYTHONPATH=src` and run from project root |
| `sounddevice import fails` | `pip install sounddevice` (also requires PortAudio system lib) |
| PyAudio errors on macOS | `brew install portaudio` then `pip install pyaudio` |
| No module `mfcc_pipeline` in dashboard.py | Check that `/src/mfcc_pipeline/__init__.py` exists (should be auto-generated) |
| Models not found | Check `--model-dir` path; default is `saved_models/mfcc` |
| SQLite locked | Close other connections; use `--db <new>.db` for separate runs |
| WAV file errors | Ensure mono, 16 kHz sample rate; use `sox` or Audacity to convert |

## Performance Tuning

### Reduce Latency
- Decrease `WINDOW_SEC` (smaller window = faster inference)
- Reduce `N_MFCC` (fewer features = smaller model)
- Use `--device cuda` if GPU available

### Improve Detection
- Increase `PEM_HISTORY` (more context for GRU)
- Lower `--thr-z` (more sensitive threshold)
- Increase `FINE_TUNE_EPOCHS` (adapt more aggressively)

### Reduce False Alarms
- Increase `THRESH_WINDOW` (smoother threshold)
- Raise `KS_P_THRESH` (less aggressive drift detection)
- Retrain on more diverse normal data

## References

- PyTorch LSTM/GRU: https://pytorch.org/docs/stable/nn.html#recurrent-layers
- MFCC theory: https://en.wikipedia.org/wiki/Mel-frequency_cepstrum
- KS test: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html

---

For entry-level setup, see [GETTING_STARTED.md](GETTING_STARTED.md).  
For system architecture, see [ARCHITECTURE.md](ARCHITECTURE.md).  
For grading checklist, see [PRD.md](PRD.md).
