# IMU Documentation (Consolidated)

This single document centralizes the IMU-specific documentation. It replaces older, multiple files under `COMP4901D/IMU Documentation/` to reduce redundancy and make maintenance easier.

Contents
- Overview
- Quick Start
- Data recording & training (detailed guide)
- Model export & deployment
- CSV formats
- Troubleshooting & best practices
- References

---

# Overview

Real-time IMU anomaly detection using a Prediction Error Model (PEM) on 6-axis IMU data (accelerometer + gyroscope). The system supports training on a desktop (recommended) and on-device inference via PyTorch Mobile (TorchScript). Adaptive z-score thresholding and optional on-device online updates are supported.

Key parameters (defaults found in `src/imu_pipeline/config.py`):
- Sample rate: 100 Hz
- Window: 2 seconds (200 samples)
- Step: 1 second
- Feature dim: 30 (6 axes × 5 statistics)
- PEM history: 10 frames
- Threshold sigma: 2.5

This guide contains recording instructions, merging & training steps, and deployment instructions to build the Android app with your trained model.

---

# Quick Start

1. Generate synthetic data (optional):

```bash
cd COMP4901D
python scripts/generate_synthetic_imu.py --duration 120
```

2. Train (quick test):

```bash
PYTHONPATH=src python scripts/imu_train.py \
    --input audio/imu_training/synthetic_normal.csv \
    --epochs 5 --device cpu
```

3. Export and copy assets to Android app:

```bash
python scripts/imu_export_model.py --model saved_models/imu/pem.pt --norm-stats saved_models/imu/norm_stats.npz --output saved_models/imu/
mkdir -p android-imu-monitor/app/src/main/assets/models
cp saved_models/imu/pem_scripted.pt android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu/norm_stats.json android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu/config.json android-imu-monitor/app/src/main/assets/models/
```

4. Build & install APK:

```bash
cd android-imu-monitor
./gradlew assembleDebug
./gradlew installDebug
```

---

# Data recording & training (full guide)

This section contains the full recording and training guide used to collect real IMU data on an Android device, merge sessions, train a PEM, and deploy it back to the phone.

Follow the instructions below exactly for consistent training data and successful deployment.

## What to record

Record three types of normal behaviour (5–10 minutes each):
- Phone still on table
- Walking with phone
- Scrolling / interacting with phone (e.g., reels)

### Recording procedure (on phone)

Open the IMU Android app, use the Record buttons for each activity type, record 5–10 minutes per session, stop recording, and note the saved CSV path (app shows it). Files are saved under:

`/sdcard/Android/data/com.anomaly.imu/files/imu_recordings/`

Typical filename examples:
- `still_session_20260503_143015.csv`
- `walking_session_20260503_143200.csv`
- `scrolling_session_20260503_143400.csv`

### Transfer CSV to computer (recommended: adb)

```bash
adb devices  # ensure phone connected and debugging enabled
adb pull /sdcard/Android/data/com.anomaly.imu/files/imu_recordings/ ./imu_recordings
ls -lah imu_recordings/
```

Or copy via USB file explorer to the same directory.

### Merge recordings for training

Recommended: merge all sessions into a single training CSV for PEM training.

```bash
python scripts/merge_imu_recordings.py --input ./imu_recordings --output audio/imu_training/all_normal_merged.csv
```

The merge script cleans columns, sorts by timestamp, and outputs only `ax,ay,az,gx,gy,gz` for training.

### Train PEM on merged data

Quick test (5 epochs):

```bash
PYTHONPATH=src python scripts/imu_train.py --input audio/imu_training/all_normal_merged.csv --output saved_models/imu_real/ --epochs 5 --device cpu
```

Full training (30 epochs, GPU preferred):

```bash
PYTHONPATH=src python scripts/imu_train.py --input audio/imu_training/all_normal_merged.csv --output saved_models/imu_real/ --epochs 30 --device cuda
```

Outputs:
- `pem.pt` — Training checkpoint
- `pem_scripted.pt` — TorchScript model for mobile
- `norm_stats.json` — Normalization stats for mobile
- `config.json` — Model metadata

---

# Model export & deployment

Copy the exported model artifacts to the Android app assets and rebuild the APK:

```bash
mkdir -p android-imu-monitor/app/src/main/assets/models
cp saved_models/imu_real/pem_scripted.pt android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_real/norm_stats.json android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_real/config.json android-imu-monitor/app/src/main/assets/models/
cd android-imu-monitor
./gradlew clean assembleDebug installDebug
```

Verify logs:

```bash
adb logcat | grep IMU_Anomaly
```

---

# CSV Formats

Recording CSV (from phone) contains:
`timestamp_ms,timestamp_iso,ax,ay,az,gx,gy,gz,activity,session_id`

After merging (training CSV) contains:
`timestamp_ms,ax,ay,az,gx,gy,gz`

The merge script removes extra columns and sorts rows by `timestamp_ms`.

---

# Troubleshooting & Best Practices

- Record multiple sessions per activity and different days/devices for robustness.
- Use at least 5-10 minutes per session; more data improves PEM performance.
- If too many false alarms: increase `THRESHOLD_SIGMA` or enable online updates.
- If model doesn't learn: check merged CSV formatting and feature normalization.

---

# References

- Android app: `android-imu-monitor/` (Kotlin implementation)
- Python backend: `src/imu_pipeline/` (feature extractor, PEM, training & export)
- Scripts: `scripts/imu_train.py`, `scripts/imu_export_model.py`, `scripts/merge_imu_recordings.py`

---

If you want I can now: (pick one)
1. Replace the existing files under `COMP4901D/IMU Documentation/` with small pointers to this consolidated README (I will do this next), or
2. Move/rename the original files and update all references across the repo to point to this consolidated README.

I will proceed to convert the old IMU Documentation files into pointers to this consolidated README unless you ask for full moves.

