# Project Description — Course Brief

## Project Overview

**Real-time Audio Anomaly Monitoring with Drift Adaptation**

Build a streaming anomaly detection system for audio that:
1. Detects anomalies using **two independent unsupervised baselines**
2. **Adapts automatically** to environmental changes (drift)
3. Compares adaptive behavior against **static (non-adaptive) baselines**
4. Reports comprehensive **system metrics** (throughput, latency, false alarm rate)

## Grading Tier System

| Tier | Requirements | Scope |
|------|--------------|-------|
| **Top-Tier** | Automated drift adaptation + two baselines + metrics comparison + UI | Full implementation |
| **Mid-Level** | Two baselines + functional UI; manual drift okay | Reduced scope |
| **Satisfactory** | One algorithm, offline only, basic metrics | Minimal scope |
| **Failing** | Algorithm broken or missing baseline | Incomplete |

## Two Implementation Approaches (Pick One)

### Approach 1: Mel Pipeline (`src/mel_pipeline/`)
- **Features:** Log-mel spectrograms (2D)
- **Baseline 1:** Conv2D Autoencoder (reconstruction error)
- **Baseline 2:** LSTM Predictor (prediction error)
- **Drift Handling:** Exponential moving average (EMA) on threshold
- **UI:** Streamlit dashboard
- **Best For:** Production, Raspberry Pi, simplest codebase
- **Complexity:** Medium

### Approach 2: MFCC Pipeline (`src/mfcc_pipeline/`)
- **Features:** MFCC coefficients (1D, 13 dimensions)
- **Baseline 1:** MLP Autoencoder (reconstruction error)
- **Baseline 2:** GRU Prediction-Error Model (future prediction error)
- **Drift Handling:** Kolmogorov-Smirnov (KS) statistical test + fine-tuning
- **UI:** Streamlit interactive lab
- **Best For:** Research, detailed drift analysis, interactive experimentation
- **Complexity:** High

**Recommendation for grading:** Choose **Mel Pipeline** (simpler, easier to debug, fewer dependencies)

## System Requirements

- **Hardware:** Any modern CPU; optional GPU (CUDA) for speedup
- **Software:** Python 3.10+, pip/venv
- **OS:** Windows, macOS, or Linux
- **Optional:** USB microphone (for live capture; offline replay works without)
- **Deployment:** Raspberry Pi OS (64-bit, tested on Pi 4)

## Key Deliverables

### 1. Working Inference Engine
- Train on normal audio
- Score incoming windows for anomaly likelihood
- Log results to database

### 2. Adaptive Threshold Logic
- Monitor distribution of scores
- Detect when signal distribution shifts (drift)
- Automatically adjust decision threshold
- Retrain or recalibrate model (architecture-dependent)

### 3. Static Baseline Comparison
- Separate experiment with **fixed** threshold
- Document performance difference (adaptive vs static)
- Show adaptive benefit via metrics

### 4. System Metrics
Report three core metrics:
- **Throughput** — windows/second
- **Latency** — milliseconds per inference (P95)
- **False Alarm Rate** — alerts per minute during normal operation

### 5. Interactive Dashboard
- Streamlit UI showing anomaly scores over time
- Threshold visualization
- Alert history and statistics
- Optional: side-by-side adaptive vs static comparison

### 6. Deployment Modes
- **Live microphone** — real-time processing
- **Offline replay** — test on WAV files
- **Raspberry Pi** — optional but recommended (mel pipeline)

## Example Drift Experiment

### Phase 1: Baseline (Normal)
```
Record 120 seconds of quiet room audio
Train models on this "normal" baseline
```

### Phase 2: Challenge (Environment Change)
```
Record 60 seconds of noisy room audio (or add fan noise)
Run pipeline on noisy audio WITHOUT retraining
```

### Phase 3: Comparison
```
Adaptive run:  pipeline adapts to noise, FAR decreases over time
Static run:    fixed threshold, FAR remains high
Conclusion:    Adaptation demonstrably helps
```

## Evaluation Criteria

✅ **Submitted & Graded On:**

1. **Code quality**
   - No hard-coded paths (use config.py)
   - Clean separation of concerns
   - Type hints on public APIs
   - Unit tests for core functions

2. **Correctness**
   - Both baselines implemented and working
   - Drift detection functional
   - Metrics accurately calculated
   - UI reflects actual system state

3. **Documentation**
   - Setup guide with dependencies
   - How to run both stacks
   - Drift experiment explanation
   - Screenshots of results

4. **Performance**
   - Throughput reported (≥0.5 win/s typical)
   - Latency tracked (≤100ms typical)
   - FAR meaningful (0.0–0.5 alerts/min during normal)

5. **Deployment**
   - Live mode works
   - Offline replay works
   - Raspberry Pi optional but bonus

## References

- **Course Brief:** `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
- **Rubric:** `judging_criteria.png` (in project root)
- **PyTorch Docs:** https://pytorch.org/
- **Librosa Docs:** https://librosa.org/

## Next Steps

1. **Read:** [GETTING_STARTED.md](GETTING_STARTED.md) — Setup & first run
2. **Choose:** Mel or MFCC pipeline
3. **Implement:** Build and test your chosen pipeline
4. **Document:** Prepare screenshots and metrics
5. **Submit:** Include code, metrics, and brief writeup

---

**For detailed grading rubric, see [PRD.md](PRD.md) § 6.**

