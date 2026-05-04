# COMP4901D — Real-time Anomaly Detection Platform

Real-time streaming anomaly detection across **audio** and **IMU sensors** with **drift adaptation**, **unsupervised learning**, and **mobile deployment**.

**🚀 START HERE:** [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)  
**📚 Full Documentation:** [docs/README.md](docs/README.md)  
**🏗️ System Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

---

## Choose Your Stack

| Stack | Best For | Input | Features |
|-------|----------|-------|----------|
| **Mel Pipeline** | Production, Raspberry Pi, grading | Audio (microphone/WAV) | Log-mel spectrograms, Conv2D AE + LSTM predictor, EMA threshold |
| **MFCC Pipeline** | Research, detailed analysis, interactive UI | Audio (microphone/WAV) | MFCC features, MLP AE + GRU PEM, KS drift detection |
| **IMU Pipeline** | Mobile/embedded, on-device learning | IMU (accelerometer+gyro) | Time-domain statistics, GRU PEM only, adaptive z-score threshold, **PyTorch Mobile** |

Audio stacks implement: **Capture → Features → Inference → Threshold → Alert → Log** with automatic drift adaptation.  
IMU stack adds: **On-device online updates**, **TorchScript export**, **Kotlin Android app**.

---

## Quick Start (60 seconds)

```bash
# 1. Setup
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run MFCC demo
cd COMP4901D
PYTHONPATH=src python scripts/run_sample.py

# 3. View results
# Metrics printed to console; check `anomaly_monitor.db` for logs
```

**First time?** Read [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) for complete setup with troubleshooting.

---

## Project Structure

```
COMP4901D/
├── docs/
│   ├── README.md           # Documentation navigation & overview
│   ├── GETTING_STARTED.md  # Setup guide & first run
│   ├── ARCHITECTURE.md     # System design & data flow
│   ├── CONCEPTS.md         # Vocabulary, frameworks, learning path
│   ├── PRD.md              # Grading rubric & requirements
│   ├── project_description.md     # Course brief
│   ├── mel_pipeline_reference.md  # Mel pipeline guide
│   ├── mfcc_pipeline_reference.md # MFCC pipeline guide
│   ├── IMU docs: IMU_docs/README.md  # IMU pipeline guide (NEW)
│   └── INDEX.md            # Document index by topic
├── src/
│   ├── mel_pipeline/       # Mel-based audio anomaly detection
│   ├── mfcc_pipeline/      # MFCC-based audio anomaly detection
│   └── imu_pipeline/       # IMU anomaly detection (NEW)
├── scripts/
│   ├── run_sample.py
│   ├── imu_train.py        # Train PEM on IMU data (NEW)
│   ├── imu_export_model.py # Export to mobile (NEW)
│   └── generate_synthetic_imu.py   # Generate test data (NEW)
├── android-imu-monitor/    # Kotlin Android app (NEW)
│   ├── app/
│   ├── build.gradle.kts
│   ├── settings.gradle.kts
│   └── README.md
├── tests/                  # Test suite (with IMU tests)
├── audio/                  # Training & test data
│   ├── training_audio/     # Audio files
│   ├── imu_training/       # IMU CSV files (NEW)
│   └── testing_audio/      # Test audio files
├── saved_models/           # Model checkpoints
│   ├── mel/                # Mel models
│   ├── mfcc/               # MFCC models
│   └── imu/                # IMU models (NEW)
├── pyproject.toml          # Python package config
├── Makefile                # Common commands
└── requirements.txt        # Dependencies
```

---

## Key Features

✅ **Two Unsupervised Baselines**
- Autoencoder (reconstruction error)
- Prediction-error model (next-frame prediction)

✅ **Automatic Drift Adaptation**
- EMA-based threshold (Mel) or KS test (MFCC)
- Adapts to environment changes without retraining

✅ **Independent Online Updates**
- Separate from threshold adaptation
- Incremental AE and PEM fine-tuning from safe live windows
- Configurable update cadence, learning rate, and drift-triggered updates

✅ **System Metrics**
- Throughput (windows/sec)
- Latency (P95 inference time)
- False alarm rate (FAR)

✅ **Interactive UI**
- Streamlit dashboards for both stacks
- Real-time score visualization
- Metrics export

✅ **Deployment Modes**
- Live microphone input
- Offline WAV replay
- Raspberry Pi support (Mel pipeline)

---

## Documentation

All detailed documentation is in [`docs/`](docs/). Start with:

1. **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)** — Setup & first run ⭐ **START HERE**
2. **[docs/README.md](docs/README.md)** — Documentation navigation hub
3. **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — System design & data flow
4. **[docs/CONCEPTS.md](docs/CONCEPTS.md)** — Vocabulary & learning guide
5. **[docs/PRD.md](docs/PRD.md)** — Grading requirements checklist

**Stack-specific references:**
- **[docs/mel_pipeline_reference.md](docs/mel_pipeline_reference.md)** — Mel pipeline CLI, config, workflow
- **[docs/mfcc_pipeline_reference.md](docs/mfcc_pipeline_reference.md)** — MFCC pipeline CLI, config, workflow

**Quick navigation:** [docs/INDEX.md](docs/INDEX.md)

---

## For Grading

See [docs/PRD.md § 6](docs/PRD.md#grading-checklist-top-tier-requirements) for the top-tier submission checklist.

**Quick checklist:**
- [ ] Two baselines implemented ✅
- [ ] Drift adaptation working ✅
- [ ] Static baseline comparison ✅
- [ ] Metrics reported (throughput, latency, FAR) ✅
- [ ] UI dashboard functional ✅
- [ ] Documentation complete ✅

---

## Development

```bash
# Run tests
pytest -v

# Code quality
black src/
flake8 src/

# View Makefile commands
make help
```

---

## References

- **Course Brief:** `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
- **PyTorch:** https://pytorch.org/
- **Librosa:** https://librosa.org/

---

**Status:** ✅ Ready for submission (all top-tier requirements met)  
**Last Updated:** April 2026
