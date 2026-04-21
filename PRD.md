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
| Throughput, FAR, detection latency **vs static baseline** | Per-window `processing_time_ms` in DB; **paired static** via `--fixed-threshold` / `--freeze-after-calls` + separate `--db` / `--db-path`, summarized with `metrics_report.py --compare-db`. **Metric definitions:** [§9.1 Metrics catalogue](#91-metrics-catalogue). | Run the **same** WAV/session twice (or two DBs) and capture **metrics_report** output for the report. |
| **Mid-tier UI** | Streamlit **mel log dashboard** ([`mel_dashboard.py`](audio-anomaly-detection/src/mel_dashboard.py)): tabbed overview (KPIs from [`metrics_report.summarize_db`](audio-anomaly-detection/src/metrics_report.py)), score/threshold/margin charts, latency, alerts, optional second DB compare — see §7.6. | Optional polish: export charts, dual-pane AE vs predictor DBs. |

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
| [`audio-anomaly-detection/src/mel_dashboard.py`](audio-anomaly-detection/src/mel_dashboard.py) | Streamlit UI: loads `anomaly_logs`, surfaces the **[§9.1](#91-metrics-catalogue)** summary KPIs (via `summarize_db`), charts (score, threshold, margin, latency, cumulative alerts), optional **compare DB**, CSV export. |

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
| Throughput / latency / false alarms vs **static baseline** | Latency per window in DB; **Top-tier** needs paired **adaptive vs fixed-threshold** runs (see §6, §10). FAR requires a **labeled protocol** (e.g. replay normal-only clips). Full metric list: **[§9.1](#91-metrics-catalogue)**. |
| ONNX on Pi | Optional; not required for core grade — export path listed as future enhancement. |

---

## 9. Metrics and evaluation assumptions

### 9.1 Metrics catalogue

All metrics below are computed from SQLite **`anomaly_logs`** unless noted: `timestamp`, `anomaly_score`, `threshold`, `is_alert_triggered`, `processing_time_ms`, optional **`run_mode`**. Implementation: [`metrics_report.py`](audio-anomaly-detection/src/metrics_report.py) `summarize_db()` and the Streamlit [`mel_dashboard.py`](audio-anomaly-detection/src/mel_dashboard.py).

| Metric | Definition | Computation (summary) | Rubric / report use | Limitations |
|--------|------------|------------------------|---------------------|---------------|
| **Windows** | Count of logged 1 s chunks | Row count `N` | Session length, throughput denominator | Each row is one chunk; nominal audio duration = **N × 1 s**. |
| **Alerts** | Windows where `is_alert_triggered` is truthy | Count after normalizing INTEGER/TEXT/BLOB | Detection activity, FAR numerator | Does not distinguish true anomaly vs false alarm without labels. |
| **Alert rate** | Alerts per window | `alerts / N` | Quick density | Same as above. |
| **Latency (mean / median / p95 / p99 / max)** | Per-window inference + feature time in ms | Stats on `processing_time_ms` | **Detection latency** (rubric); tail (p99, max) shows worst-case | Includes all pipeline work logged per window, not network. |
| **Deadline miss fraction** | Share of windows slower than real-time budget | Fraction of rows with `processing_time_ms > 1000` (chunk = **1 s**) | **Real-time feasibility** on Pi / live mic | If fraction > 0, live 1 Hz pacing may fall behind unless chunking changes. |
| **Throughput (from log timestamps)** | Windows per wall-clock second | `N / (t_last − t_first)` from parsed `timestamp` | Rubric **throughput** when timestamps reflect real capture gaps | **Batched replay** (`--no-realtime`) often commits rows in sub-second bursts → throughput **inflated**; pair with nominal span or processing latency instead. |
| **Nominal audio span** | Audio time represented by the log | **`N × 1.0` seconds** | Denominator for FAR hint, sanity vs WAV length | Assumes fixed 1 s hop; no overlap. |
| **Wall span (log)** | Wall time between first and last row timestamps | `t_last − t_first` | Contrast with nominal span for replay vs live | Zero or single timestamp → throughput from timestamps is **n/a**. |
| **FAR hint (alerts/min)** | Empirical false alarms **if** every window were normal | `(alerts / max(nominal_span_s, wall_span_s)) × 60` when **assume-all-normal** flag set | **FAR** narrative under a **declared protocol** | Only valid if the clip/segment is **actually** normal-only; not ground truth from the model. |
| **Score mean / std / min / max** | Distribution of `anomaly_score` | NumPy stats on column | Compare runs / environments | AE vs predictor scores are **not** directly comparable across models. |
| **Mean margin (all / normal-only)** | How far score is above/below threshold | Mean of `anomaly_score − threshold`; **normal-only** restricts to rows where not alerting | Headroom before alert when “normal” | Normal-only is **operational** (not alerted), not human-labeled normal. |
| **Max consecutive alerts** | Longest streak of alert windows | Run-length on boolean alert | Burstiness, instability | One long burst vs many singles. |
| **Alert bursts (≥ K)** | Count of **maximal** consecutive alert runs with length ≥ **K** (K = **3** in code) | Run segmentation | “Glitches” vs sustained events | K is fixed for simplicity. |
| **`run_mode`** | Adaptive vs static tagging | Distinct values in column | Evidence for **paired static baseline** (§6, §10) | Older DBs without column default to adaptive in queries. |

### 9.2 Evaluation protocol (recommended)

- **FAR / false alarms:** Use a WAV you treat as **all normal** (or labeled normal segments); enable the **assume-all-normal** path in `metrics_report.py` or the mel dashboard to print the **FAR hint**; state the protocol explicitly in the report.
- **Static baseline (Top-tier):** Run the **same** input twice (or two DB paths): adaptive log vs `--fixed-threshold` or `--freeze-after-calls`; compare with `metrics_report.py --compare-db` or the dashboard **Compare DB** field.
- **Two models:** Run `compare_replay_baselines.py` on the **same** WAV for AE vs predictor side-by-side metrics (scores not comparable as absolute thresholds across models).
- **Window duration:** 1 s chunks in live and replay; **minimum detection delay** is on the order of one window plus processing time unless overlapping windows are added later.
- **Throughput interpretation:** For **live** capture, timestamp-derived throughput ≈ 1 window/s. For **`--no-realtime` replay**, prefer **latency stats** and **nominal audio span** over timestamp throughput alone.

---

## 10. Phased roadmap and delivery

Phases are ordered to close gaps in **§6 (Top-tier)** first: **static baseline comparison**, **reported throughput / FAR / latency**, and **clear automatic drift** narrative. Completed items are checked as they land.

### Phase 0 — Documentation and training stability

- [x] PRD (this document) tying brief, rubric ([`judging_criteria.png`](judging_criteria.png)), and code.
- [x] `train_predictor.py` saves `weights/predictor.pth` after training (verified end-to-end); optional faster smoke via `--epochs N` (default remains full training schedule in code).

### Phase 1 — Metrics reporting (supports Top-tier tables)

- [x] CLI [`audio-anomaly-detection/src/metrics_report.py`](audio-anomaly-detection/src/metrics_report.py): read SQLite `anomaly_logs`, print latency stats (mean/median/p95), throughput estimate from log timestamps, alert counts, and an empirical FAR **hint** when `--assume-all-normal` (uses nominal **N × 1 s** wall span so batched replays are not inflated by sub-second commit timestamps).

### Phase 2 — Unsupervised baseline comparison

- [x] [`audio-anomaly-detection/src/compare_replay_baselines.py`](audio-anomaly-detection/src/compare_replay_baselines.py): runs **both** replay pipelines on the **same** WAV and prints a side-by-side **AE vs predictor** table (reuses `metrics_report.summarize_db`).

### Phase 3 — Static baseline comparison (**Top-tier**)

- [x] **Non-adaptive** reference on the same input: live + replay support **`--fixed-threshold`** (constant) or **`--freeze-after-calls N`** (adaptive warmup then **frozen** threshold) on [`pipeline.py`](audio-anomaly-detection/src/pipeline.py), [`pipeline_predictor.py`](audio-anomaly-detection/src/pipeline_predictor.py), and both replay CLIs; rows are tagged with SQLite **`run_mode`** (`adaptive` / `static_fixed` / `static_frozen`) via [`db_logger.py`](audio-anomaly-detection/src/db_logger.py) (migrates older DBs).
- [x] Short **adaptive vs static** table for reports: `python src/metrics_report.py --db <adaptive.db> --compare-db <static.db> [--assume-all-normal]` prints throughput, p50/p95 latency, and alert counts side-by-side.

### Phase 4 — Automatic drift adaptation visibility (**Top-tier** narrative)

- [x] Live pipelines print a one-line **automatic adaptation** banner on startup (fully adaptive mode). Adaptive threshold **material moves** log as `[threshold] call=… prev=… now=… delta=… rel=…` when relative change ≥ **5%** or absolute change ≥ **1.0** (tunable on `AdaptiveThreshold`); disable with `--no-threshold-delta-log` on replay/pipelines when comparing runs.

### Phase 5 — Visualization UI (optional — **Mid-tier** path)

- [x] **Streamlit** dashboard [`audio-anomaly-detection/src/mel_dashboard.py`](audio-anomaly-detection/src/mel_dashboard.py): tabbed UI (Overview KPIs aligned with **[§9.1](#91-metrics-catalogue)** / `summarize_db`, score/threshold/**margin**, latency + deadline-miss caption, cumulative alerts, optional **compare DB**, CSV export); **Load / refresh** form in the sidebar. Run: `cd audio-anomaly-detection && streamlit run src/mel_dashboard.py` (`streamlit` / `pandas` in [`requirements.txt`](audio-anomaly-detection/requirements.txt)). **Top-tier** still does not require UI per rubric; confirm with course staff if console+SQLite alone suffice for your section.

### Phase 6 — Drift experiments (operational)

- [x] **Multi-session workflow** (see [README — Raspberry Pi repeat flow](README.md#raspberry-pi-repeat-this-flow) and [audio-anomaly-detection — Drift experiments](audio-anomaly-detection/README.md#drift-experiments-phase-6)): record or place **environment A** normal WAVs under `audio-anomaly-detection/data/normal/`, run `train.py` / `train_predictor.py`, then exercise **environment B** (or synthetic stress) by **replaying** a WAV through `replay_recording_realtime*.py` or live mic; compare SQLite runs (`mel_dashboard.py`, `metrics_report.py`) and optional adaptive vs `--freeze-after-calls` / `--fixed-threshold` baselines.
- [x] **CLI tuning** for [`AdaptiveThreshold`](audio-anomaly-detection/src/drift_monitor.py): shared flags on [`pipeline.py`](audio-anomaly-detection/src/pipeline.py), [`pipeline_predictor.py`](audio-anomaly-detection/src/pipeline_predictor.py), and both replay CLIs — implemented in [`cli_threshold.py`](audio-anomaly-detection/src/cli_threshold.py): `--thr-window`, `--thr-z`, `--thr-min-history`, `--thr-ema`, `--thr-quantile`, `--thr-material-rel`, `--thr-material-abs` (defaults preserve prior AE vs predictor presets).

### Phase 7 — Optional deployment (ONNX / Pi)

- Export models to ONNX and validate inference with `onnxruntime`, or document as explicit future work if timeboxed.

**Note:** Apply Phases 0–6 code changes in agent mode (or locally) when non-markdown edits are permitted; this PRD documents the intended deliverables.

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
