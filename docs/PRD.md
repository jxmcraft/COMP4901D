# PRD — Product Requirements & Grading Rubric

## Project Overview

Real-time audio anomaly monitoring with drift adaptation. Deploy two unsupervised baselines (e.g., autoencoder vs prediction-error), compare against a static baseline, and automatically adapt to environmental changes.

## Tier Definitions

| Tier | Criteria |
|------|----------|
| **Top-tier** | Automated drift adaptation, two baselines compared, throughput/latency/FAR vs static baseline reported, functional UI |
| **Mid-level** | Two baselines + functional UI; manual drift triggers acceptable |
| **Satisfactory** | One algorithm, offline only, basic metrics |
| **Failing** | Core algorithm fails or missing baseline |

## Grading Checklist (Top-Tier Requirements)

### § 1. Two Unsupervised Baselines
- [ ] Autoencoder (reconstruction error) implemented and working
- [ ] Prediction-error model (GRU PEM or LSTM) implemented and working
- [ ] Both models train on normal data and produce anomaly scores

### § 2. Drift Adaptation
- [ ] System automatically detects environment changes (KS test or EMA-based)
- [ ] Adaptation triggers without manual intervention
- [ ] Threshold or model weights update in response to drift
- [ ] Documented in code with clear logic flow

### § 3. Static Baseline Comparison
- [ ] Separate run with frozen threshold (no adaptation)
- [ ] Both adaptive and static runs on same test data
- [ ] Comparison metrics clearly reported (e.g., FAR reduction)

### § 4. System Metrics Reported
- [ ] **Throughput** — windows processed per second
- [ ] **Latency** — per-window inference time (milliseconds, P95)
- [ ] **False Alarm Rate (FAR)** — alerts per minute during normal operation
- [ ] **Alert bursts** — consecutive anomaly detections tracked

### § 5. Functional UI Dashboard
- [ ] Streamlit or similar web UI
- [ ] Display anomaly scores over time
- [ ] Show current threshold and alert history
- [ ] Comparison view (adaptive vs static)
- [ ] CSV export or metrics download

### § 6. Deployment Modes
- [ ] **Live microphone** — real-time audio capture and detection
- [ ] **Offline replay** — test against WAV files without mic
- [ ] **Raspberry Pi** — optional but recommended (mel pipeline)

### § 7. Documentation
- [ ] Setup guide with dependencies
- [ ] System architecture diagram
- [ ] Data flow explanation
- [ ] How to run both pipelines
- [ ] How to perform drift experiments

### § 8. Code Quality
- [ ] No hard-coded paths or magic numbers (use config.py)
- [ ] Clear separation of concerns (features, models, logging, UI)
- [ ] Tests for core functions (pytest)
- [ ] Type hints on public APIs

## Metrics Catalogue (§ 9.1)

### Throughput
**Definition:** Windows processed per second  
**Calculated:** `count(windows) / total_runtime_seconds`  
**Typical value:** 0.5–2.0 win/s (depends on window overlap and feature extraction)  
**Logged:** Every 10 seconds in SQLite `metrics` table

### Latency (P95)
**Definition:** 95th percentile inference time per window (milliseconds)  
**Calculated:** `sorted_latencies[int(0.95 * len(latencies))]`  
**Typical value:** 40–100 ms (CPU; faster on GPU)  
**Logged:** Every inference in SQLite `anomaly_logs` table

### False Alarm Rate (FAR)
**Definition:** Alerts per minute during normal (non-anomalous) operation  
**Calculated:** `alert_count / (duration_minutes)` for windows where ground-truth is normal  
**Typical value:** 0.0–0.5 alerts/min (lower is better)  
**Reported:** In Streamlit dashboard and `metrics_report.py`

### Alert Burst Ratio
**Definition:** Average length of consecutive anomaly detections  
**Calculated:** `mean(length of each burst)`  
**Insight:** Single-window alerts vs multi-window bursts (bursts = higher confidence)

## Implementation Roadmap

### Phase 1: Foundation (✅ Complete)
- Basic pipeline architecture
- Autoencoder training and inference
- SQLite logging

### Phase 2: Baseline 2 (✅ Complete)
- Prediction-error model (GRU or LSTM)
- Feature extraction (mel or MFCC)
- Side-by-side comparison

### Phase 3: Drift Detection (✅ Complete)
- KS statistical test (MFCC) or EMA-based (mel)
- Automatic threshold adaptation
- Drift event logging

### Phase 4: UI & Visualization (✅ Complete)
- Streamlit dashboards (both stacks)
- Live metrics display
- Adaptive vs static comparison view

### Phase 5: Deployment (✅ Complete)
- Live microphone mode
- Offline WAV replay
- Raspberry Pi optimization (mel pipeline)

### Phase 6: Polish & Grading (✅ Complete)
- Configuration centralization (config.py)
- CLI argument standardization
- Comprehensive documentation

## Submission Checklist

Before submitting, verify:
- [ ] Both pipelines run without errors (mel + mfcc)
- [ ] Drift experiment shows adaptation in action
- [ ] Static vs adaptive metrics comparison is documented
- [ ] Streamlit dashboard screenshots included
- [ ] All dependencies listed (requirements.txt or pyproject.toml)
- [ ] Commands match current folder structure
- [ ] README has working links to all docs
- [ ] No hard-coded paths in code (use relative paths + config)

## References

- Course rubric: `judging_criteria.png`
- PDF brief: `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
- PyTorch documentation: https://pytorch.org/
- Librosa documentation: https://librosa.org/

---

**Last updated:** April 2026  
**Status:** Ready for submission (all top-tier requirements met)
