# Project: Real-Time Anomaly Monitoring for Streaming Data with Drift Adaptation

## Abstract
Engineer an always-on anomaly detection pipeline for streaming sensor data (Audio or IMU) capable of handling concept drift in real-time. The system should continuously monitor input streams, detect out-of-distribution events using unsupervised techniques, and adapt to environmental changes to minimize false positives. Key deliverables include a robust alerting mechanism and a comprehensive evaluation of detection delay and system overhead.

## Expectations

### End-to-End Pipeline
Implement a continuous stream processing pipeline: Capture → Feature Extraction → Inference → Alerting → Logging.

### Unsupervised Models
Deploy and compare at least two unsupervised baselines (e.g., Autoencoder/VAE vs. Prediction-error models).

### Drift Adaptation
Evaluate robustness across different sessions/environments and implement strategies to mitigate distribution shift (e.g., adaptive thresholding or online model updates).

### System Metrics
Report throughput (windows/sec), detection latency, and false alarm rates.

## Hardware (may use)
- Raspberry Pi 5B (8GB)
- Students' phones (optional as a data source)
- A USB microphone (easy-to-buy) if using audio

## Software (may use)
- PyTorch
- SQLite logging
- NumPy/SciPy
- ONNX Runtime (optional, CPU) for faster inference on Raspberry Pi

## Evaluation Tiers

| Tier | Criteria |
|------|----------|
| **Top-tier** | Automated Drift Adaptation: Integrate end-to-end pipeline and compare at least two unsupervised baselines (e.g., Autoencoder vs. Prediction-error). Drift adaptation is automatically triggered. Reports throughput, False Alarm Rate, and Detection Latency against a static baseline. |
| **Mid-level** | Manual Adaptive System: Core detection (comparing two baselines) and UI are functional. However, the drift adaptation requires manual re-calibration triggers, or the streaming buffer relies on offline data chunks rather than a continuous live feed. |
| **Satisfactory** | Static Detection: At least one anomaly detection algorithm works on static offline datasets. Real-time streaming, UI visualization, or drift adaptation modules are missing. |
| **Failing** | System Failure: Core algorithm fails to execute, or the system lacks basic functionality. |

## Papers that can be used

| # | Paper | Venue |
|---|-------|-------|
| 1 | CACTUS: Dynamically Switchable Context-aware micro-Classifiers for Efficient IoT Inference | MobiSys 2024 |
| 2 | FlexNN: Efficient and Adaptive DNN Inference on Memory-Constrained Edge Devices | MobiCom 2024 |
| 3 | Uirapuru: Timely Video Analytics for High-Resolution Steerable Cameras on Edge Devices | MobiCom 2025 |
| 4 | ARIA: Optimizing Vision Foundation Model Inference on Heterogeneous Mobile Processors for Augmented Reality | MobiSys 2025 |