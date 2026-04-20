# Product Requirements Document — Real-Time Anomaly Monitor (Audio)

## 0. Repository note

Sections **1–12** below focus on the **`audio-anomaly-detection/`** stack (log-mel features, convolutional autoencoder, LSTM predictor, adaptive thresholds). The repository also ships **`anomaly_monitor/`**: MFCC/spectral features, MLP autoencoder + GRU prediction-error model, optional KS drift and performance monitoring, Streamlit UI — see [`TUTORIAL.md`](TUTORIAL.md) and the root [`README.md`](README.md).


## 1. Document purpose

This PRD aligns the course project brief (**streaming anomaly detection with drift adaptation and system metrics**) with this repository’s implementation. It also maps work to the **course judging criteria** ([`judging_criteria.png`](judging_criteria.png)) so the team can aim at a defined tier (default target: **Top-tier** where feasible).

**Course reference:** Project 2 — Real-Time Anomaly Monitoring for Streaming Data with Drift Adaptation (audio or IMU; this repo uses **audio**).

---

## 2. Course judging criteria (rubric)

The project is evaluated on four tiers. Requirements below are summarized from the rubric image; wording is aligned to grading intent, not a substitute for official instructions.

| Tier | Theme | What graders expect |
|------|--------|---------------------|
| **Top-tier** | **Automated drift adaptation** | **End-to-end** integrated pipeline. **At least two unsupervised baselines** (e.g. autoencoder vs prediction-error). **Drift adaptation must be automatically triggered** (no reliance on manual re-calibration to adapt). The system must **report throughput, false alarm rate (FAR), and detection latency**, each **compared against a static baseline** (same setup but non-adaptive / fixed-threshold reference). |
| **Mid-level** | **Manual adaptive system** | **Core detection works** with **two baselines**. **User interface (UI) is functional.** Limitations that cap tier: drift adaptation needs **manual re-calibration triggers**, **or** the “stream” is **offline chunks** rather than a **continuous live** feed. |
| **Satisfactory** | **Static detection** | At least **one** anomaly algorithm on **static offline** data. **Deficiencies:** missing real-time streaming, **UI visualization**, and/or **drift adaptation**. |
| **Failing** | **System failure** | Core algorithm does not run, or the system lacks **basic streaming** and **visualization** components. |

**How to read tiers together:** Top-tier emphasizes **automation** of drift handling and **quantitative comparison** of throughput, FAR, and latency **versus a static (non-adaptive) baseline**. Mid-tier emphasizes a **working UI** but allows **manual** drift handling or **non-live** streaming. This PRD’s roadmap prioritizes **Top-tier** automation and static-baseline metrics; a **minimal UI** (e.g. live plots or dashboard) remains optional unless the team explicitly chases **Mid-tier** as defined.

---

## 3. Vision and problem statement

Build an **always-on** pipeline that ingests streaming microphone audio, converts it to features, scores each window with **unsupervised** models, adapts to **environment drift** so benign shifts do not flood alerts, and **logs** decisions for analysis. Success includes measurable **latency**, **throughput**, and controlled **false alarms** under documented test protocols.

---

## 4. Goals (from project brief)

| Goal | Description |
|------|-------------|
| **End-to-end pipeline** | Continuous flow: Capture → Feature extraction → Inference → Alerting → Logging. |
| **Two unsupervised baselines** | Compare at least two approaches (e.g. reconstruction vs prediction error). |
| **Drift adaptation** | Mitigate distribution shift (e.g. adaptive thresholding; optional online model updates). |
| **System metrics** | Report throughput (windows/sec), detection/processing latency, and false alarm rates where evaluable. |

**Allowed / suggested stack (brief):** PyTorch, SQLite, NumPy/SciPy, optional ONNX Runtime (e.g. Raspberry Pi).

---

## 5. Non-goals (current scope)

- **IMU modality** — Not implemented; audio only.
- **Production multi-tenant service** — Single-machine CLI pipelines and local SQLite.
- **Guaranteed online learning** — Optional stretch; baseline product uses **adaptive thresholding** without weight updates unless explicitly added later.

---

## 6. Tier alignment (rubric vs this repo)

Use this as a self-check before submission; final grading is at instructor discretion.

| Rubric item | This repository (today) | Gap vs **Top-tier** |
|-------------|-------------------------|----------------------|
| End-to-end pipeline | Yes: capture → mel → model → threshold → alert → SQLite (`pipeline.py`, `pipeline_predictor.py`). | None if demo runs end-to-end. |
| Two unsupervised baselines | Yes: convolutional AE + LSTM next-frame predictor. | Run both in evaluation; document comparison. |
| Drift adaptation **automatically triggered** | **Adaptive threshold** updates continuously from accepted-normal score history (`drift_monitor.py`); no user action required per window. | Strengthen the **write-up**: state explicitly that adaptation is **automatic** (not manual retrain). Optional: log when threshold jumps or add a simple drift statistic so “triggered” is visible in logs or UI. |
| Throughput, FAR, detection latency **vs static baseline** | Per-window `processing_time_ms` in DB; no built-in **paired** static run. | Add a **fixed-threshold** or **frozen-early-threshold** mode on the **same** replay/live session and tabulate adaptive vs static side-by-side (throughput, alert count/FAR on labeled normal, latency). |
| **Mid-tier UI** | Console + SQLite only; **no dedicated visualization UI**. | If rubric requires UI for Mid, add a minimal viewer (e.g. Streamlit/plotly or matplotlib window) for scores/thresholds/alerts over time. |

**Avoid Satisfactory / Failing gaps:** Keep **live** `sounddevice` path working; do not rely on offline files alone for the primary demo unless documenting a deliberate fallback.

---

## 7. Current implementation (inventory)

Application code lives under **`audio-anomaly-detection/`**. Run scripts with working directory **`audio-anomaly-detection`** so `data/`, `weights/`, and DB paths resolve as documented in the root [`README.md`](README.md).

### 7.1 Capture

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/record_data.py`](audio-anomaly-detection/src/record_data.py) | Records mono WAV (default 16 kHz) to `data/normal/` or `data/anomalous/`. |

### 7.2 Feature extraction

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/features.py`](audio-anomaly-detection/src/features.py) | Log-mel spectrogram (64 mel bins), per-chunk min–max normalization, pad/truncate to **32** time frames. |

### 7.3 Baseline A — Convolutional autoencoder

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/models/autoencoder.py`](audio-anomaly-detection/src/models/autoencoder.py) | Conv2D encoder/decoder; reconstruction target = input mel tensor. |
| [`audio-anomaly-detection/src/train.py`](audio-anomaly-detection/src/train.py) | Trains on **normal-only** chunks from `data/normal/`; writes `weights/autoencoder.pth`. |
| [`audio-anomaly-detection/src/pipeline.py`](audio-anomaly-detection/src/pipeline.py) | Live mic: 1 s chunks → mel → MSE reconstruction error × scale → adaptive threshold → SQLite + console alert. |

### 7.4 Baseline B — Next-frame predictor (prediction error)

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/models/predictor.py`](audio-anomaly-detection/src/models/predictor.py) | LSTM + MLP head; predicts next mel frame sequence from previous frames. |
| [`audio-anomaly-detection/src/train_predictor.py`](audio-anomaly-detection/src/train_predictor.py) | Trains on normal data; writes `weights/predictor.pth`. |
| [`audio-anomaly-detection/src/pipeline_predictor.py`](audio-anomaly-detection/src/pipeline_predictor.py) | Live mic: prediction MSE × scale → same drift/logging pattern (separate DB file). |

### 7.5 Drift handling

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/drift_monitor.py`](audio-anomaly-detection/src/drift_monitor.py) | `AdaptiveThreshold`: rolling history of **accepted normal** scores, target = max(mean + z·std, high quantile), **EMA**-smoothed threshold; anomalies do not pollute the baseline window. |

### 7.6 Alerting and logging

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/db_logger.py`](audio-anomaly-detection/src/db_logger.py) | SQLite table `anomaly_logs`: timestamp, score, threshold, alert flag, `processing_time_ms`. Alerts also print to stdout. |

### 7.7 Offline replay (session / file testing without live mic)

| Component | Role |
|-----------|------|
| [`audio-anomaly-detection/src/replay_recording_realtime.py`](audio-anomaly-detection/src/replay_recording_realtime.py) | Replays a WAV through the **autoencoder** pipeline (optional real-time pacing). |
| [`audio-anomaly-detection/src/replay_recording_realtime_predictor.py`](audio-anomaly-detection/src/replay_recording_realtime_predictor.py) | Same for the **predictor** pipeline. |

### 7.8 Repository layout notes

- **Authoritative training data** for the scripts above: `audio-anomaly-detection/data/normal/` (and `data/anomalous/` for tests).
- The repo may contain other paths (e.g. root `data/training/recordings/`, root `models/*.pt`) that are **not** wired into `train.py` / `train_predictor.py`; treat them as auxiliary unless integrated explicitly.

---

## 8. Requirements traceability (brief → implementation)

| Brief expectation | Status |
|-------------------|--------|
| Streaming capture | Implemented: `record_data.py`, live `InputStream` in pipelines. |
| Feature extraction | Implemented: `features.py`. |
| ≥2 unsupervised models | Implemented: autoencoder + LSTM predictor. |
| Drift mitigation | Implemented: adaptive threshold; online weight updates optional / not default. |
| Alerting | Implemented: console + DB flag. |
| SQLite logging | Implemented: `db_logger.py`. |
| Throughput / latency / false alarms vs **static baseline** | Latency per window in DB; **Top-tier** needs paired **adaptive vs fixed-threshold** runs (see §6, §10). FAR requires a **labeled protocol** (e.g. replay normal-only clips). |
| ONNX on Pi | Optional; not required for core grade — export path listed as future enhancement. |

---

## 9. Metrics and evaluation assumptions

- **Window duration:** 1 s chunks in live and replay pipelines; **minimum detection delay** is on the order of one window plus processing time unless overlapping windows are added later.
- **Throughput:** Approximate windows/sec ≈ 1 / (mean chunk processing time) when the pipeline is not artificially sleep-limited; replay `--no-realtime` measures pure processing speed.
- **False alarm rate (FAR):** Not derivable from scores alone. Use controlled replays: e.g. label a WAV as “all normal” and count `is_alert_triggered`; or segment-level labels in a separate file (future).

---

## 10. Phased roadmap and delivery

Phases are ordered to close gaps in **§6 (Top-tier)** first: **static baseline comparison**, **reported throughput / FAR / latency**, and **clear automatic drift** narrative. Completed items are checked as they land.

### Phase 0 — Documentation and training stability

- [x] PRD (this document) tying brief, rubric ([`judging_criteria.png`](judging_criteria.png)), and code.
- [ ] Fix `train_predictor.py` post-training save path so predictor training runs end-to-end (indentation bug: `torch.save` / final `print` must align with `os.makedirs` after the epoch loop).

### Phase 1 — Metrics reporting (supports Top-tier tables)

- [ ] CLI `metrics_report.py`: read SQLite logs, print latency stats (mean/median/p95), throughput estimate, alert counts / empirical FAR on normal-only replays.

### Phase 2 — Unsupervised baseline comparison

- [ ] `compare_replay_baselines.py` (or equivalent): run **both** replay pipelines on the **same** WAV, summarize metrics for side-by-side **AE vs predictor** comparison.

### Phase 3 — Static baseline comparison (**Top-tier**)

- [ ] Add a **non-adaptive** reference on the same input: e.g. **fixed threshold** (constant or set once from first N windows) or **disable EMA updates** after warmup; log to a second DB or tag run type.
- [ ] Produce a short table for the report/demo: **adaptive vs static** — throughput (windows/sec), **detection latency** (p50/p95 processing time), **FAR** on labeled normal segments, and alert counts.

### Phase 4 — Automatic drift adaptation visibility (**Top-tier** narrative)

- [ ] In report or logs: one paragraph + optional log lines stating that **no manual re-calibration** is required for threshold adaptation; optional: log threshold delta or a drift proxy when the adaptive threshold updates materially.

### Phase 5 — Visualization UI (optional — **Mid-tier** path)

- [ ] If the team targets **Mid-tier**’s “functional UI,” add a minimal dashboard (e.g. Streamlit or live matplotlib) plotting score, threshold, and alerts over time. **Top-tier** does not require this per rubric, but **Failing** cites lack of basic visualization—confirm with course staff whether console+SQLite suffice.

### Phase 6 — Drift experiments (operational)

- Document multi-session workflow: train on environment A, test in B via replay; tune `AdaptiveThreshold` parameters (`window_size`, `z_multiplier`, `quantile_guard`, `ema_alpha`) via CLI or constants.
- Optional: argparse for threshold parameters on `pipeline.py` / `pipeline_predictor.py`.

### Phase 7 — Optional deployment (ONNX / Pi)

- Export models to ONNX and validate inference with `onnxruntime`, or document as explicit future work if timeboxed.

**Note:** Apply Phases 0–4 code changes in agent mode (or locally) when non-markdown edits are permitted; this PRD documents the intended deliverables.

---

## 11. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Wrong working directory breaks paths | Always `cd audio-anomaly-detection` before running `src/*.py`; see root README. |
| Drift causes many false positives | Tune adaptive threshold; collect fresh normal data; use replay to reproduce. |
| Predictor vs AE scores not comparable | Compare ranks/alerts per window on the **same** replay file, not absolute score thresholds across models. |

---

## 12. References

- Rubric image: [`judging_criteria.png`](judging_criteria.png)
- Root runbook: [`README.md`](README.md)
- Module overview: [`audio-anomaly-detection/README.md`](audio-anomaly-detection/README.md)
- Project brief PDF: `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
