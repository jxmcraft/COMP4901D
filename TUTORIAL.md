# Tutorial: real-time anomaly monitoring (streaming audio)

This guide walks you from **first run** to a setup that matches the **course project description** ([`project_description.md`](project_description.md)) and the technical spec ([`PRD.md`](PRD.md)). Read the **Glossary** first if any term is unfamiliar.

---

## How this project maps to `project_description.md`

The official brief allows **Audio or IMU**. This repository implements the **audio** path end-to-end; the same *ideas* (streaming, drift, metrics) transfer to IMU if you swap capture and features.

| Course expectation | What this repo does | Where to look |
|-------------------|---------------------|---------------|
| **End-to-end pipeline:** Capture → Features → Inference → Alerting → Logging | Sliding-window audio → MFCC-style features → two models → thresholds & SQLite | [`anomaly_monitor/main.py`](anomaly_monitor/main.py), package modules |
| **Two unsupervised baselines** | **Autoencoder (AE)** reconstruction error vs **GRU prediction-error (PEM)** | [`anomaly_monitor/models.py`](anomaly_monitor/models.py) |
| **Drift adaptation** | Statistical **KS** test + **performance monitoring** + **fine-tuning** when drift is confirmed | [`anomaly_monitor/drift_detector.py`](anomaly_monitor/drift_detector.py), [`adaptation.py`](anomaly_monitor/adaptation.py) |
| **Alerting** | Per-window scores vs adaptive (or fixed) thresholds; rows in `alerts` | [`anomaly_monitor/alert_manager.py`](anomaly_monitor/alert_manager.py) |
| **Metrics:** throughput, latency, false alarms | Logged to **`metrics`** table + console; FAR from logged alerts | [`anomaly_monitor/metrics_logger.py`](anomaly_monitor/metrics_logger.py) |
| **Compare vs static baseline** | Run with **`--baseline`** (fixed thresholds, no drift path) vs default adaptive | [CLI / README](README.md) |
| **Software:** PyTorch, SQLite, NumPy/SciPy | Used throughout; optional **ONNX** not implemented (see PRD) | [`requirements.txt`](requirements.txt) |
| **Hardware:** Pi, phone, USB mic | **WAV file** + optional **`--mic`** (PyAudio); Pi is a deployment target, not required for the course demo | [`audio_capture.py`](anomaly_monitor/audio_capture.py) |
| **Papers (optional)** | Listed in the brief; **not** required in code—use as related work | [§ Papers and related work](#papers-and-related-work-course-list) |

### Evaluation tiers (how to position your demo)

From [`project_description.md`](project_description.md):

| Tier | What to show | Suggested commands / evidence |
|------|----------------|------------------------------|
| **Top-tier** | Full pipeline, **two** models, **automatic** drift handling, **metrics vs baseline** | Default run + `--baseline` on same/long WAV; SQLite + plots; optional Streamlit **Monitor** |
| **Mid-level** | Two models + UI work; drift **manual** or **chunked** “pseudo-stream” | You still have auto drift—emphasize **manual** recalibration only if you disable drift in a fork; file streaming is already continuous within one WAV |
| **Satisfactory** | One algorithm, offline only | You exceed this if you run `main` on a WAV with two models |
| **Failing** | Crashes / no core behavior | Fix env (see [README](README.md)), use `scripts/run_sample.py` |

---

## Glossary

**Anomaly (in this project)**  
A window of audio whose **features** look “unusual” relative to what the models saw during **training on normal data**—flagged when a **score** exceeds a **threshold**. This is **unsupervised**: no labeled “anomaly” column is required.

**Autoencoder (AE)**  
A neural network that compresses the feature vector and reconstructs it. **Reconstruction error** (e.g. mean squared error) is the **anomaly score**: normal windows reconstruct well; unusual patterns often reconstruct poorly.

**Prediction-error model (PEM)**  
Here, a **GRU** that predicts the **next** feature vector from recent history. **Prediction error** is the anomaly score: if the future is hard to predict, the window may be anomalous or the world has changed.

**Baseline run (`--baseline`)**  
**Fixed thresholds** learned from an initial calibration segment; **no** KS drift detector and **no** fine-tuning. Used as a **comparison** to the adaptive system for reports (FAR, behavior after environment change).

**Concept drift**  
The statistical distribution of “normal” audio **changes over time** (new room, fan, street noise). The model trained on old normal data may **false-alarm** or **miss** unless the system adapts.

**Feature vector**  
Each **2 s** slice of audio is summarized as **16 numbers** (13 MFCCs + spectral centroid + rolloff + zero-crossing rate), then **normalized** with running statistics.

**False alarm rate (FAR)**  
Roughly: how often the system **alerts** during periods you treat as **normal**, per minute per model. In code, tied to **logged** alerts and **metrics** intervals—document your assumptions in the report.

**Drift detector**  
Combines: (1) **KS test** on feature distribution (reference vs recent windows), (2) **performance monitoring** (would-alert rate during a short window), (3) **confirmation** before adaptation.

**KS test (Kolmogorov–Smirnov)**  
A statistical test comparing two batches of **1D summaries** (here, L2 norm of feature vectors). A small **p-value** suggests the **recent** windows look different from the **reference** batch.

**Performance-monitoring window**  
After a KS “suspicion,” the next **N** windows are treated as **diagnostic normal**: the system counts **would-fire** alerts **without** writing them to `alerts` (so FAR stays interpretable). High would-fire rate ⇒ model considered **degraded**.

**Adaptation (fine-tuning)**  
When drift is **confirmed**, the **degraded** model(s) are **fine-tuned** on a buffer of features from that monitoring window; thresholds and KS reference are **reset**.

**Sliding window**  
**Window length** 2 s, **hop** 1 s: overlapping chunks, like streaming ASR—good for “always-on” behavior.

**Throughput (windows/sec)**  
How many windows processed per second (often **>> 1** without `--wall-clock`).

**Wall-clock pacing (`--wall-clock`)**  
Adds sleep so wall time ≈ **one hop per second**—useful for **live dashboards** and demos, not for max throughput numbers.

**SQLite tables**  
- **`inferences`**: scores and thresholds per window  
- **`alerts`**: threshold crossings  
- **`drift_events`**: KS / adaptation actions  
- **`metrics`**: periodic throughput, latency, FAR estimates  

**Training folder (`data/training/`)**  
Standard place for WAVs used by the **Streamlit** UI; keeps data separate from code.

---

## Prerequisites

- **Python 3.10+** in a **dedicated venv** (see [README — Setup](README.md)—avoid **mixed conda + python.org** venvs).
- **FFmpeg** is not required; audio is read with **`wave`** + **librosa** (see `requirements.txt`).

---

## Part 1 — Install and smoke test

From the **project root** (folder that contains `anomaly_monitor/`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=. python scripts/run_sample.py
```

You should see a **metrics line** and no traceback. This checks **torch**, **librosa**, **SQLite**, and the full loop on a **synthetic** WAV.

---

## Part 2 — Your first real recording

1. Record **mono, 16 kHz, 16-bit PCM WAV** (e.g. `sox`/`rec` as in your notes).  
2. **Length:** at least ~**49 s** for default settings (see `TRAIN_WINDOWS` and `STEP_SEC` in [`anomaly_monitor/config.py`](anomaly_monitor/config.py)).  
3. Place the file either:
   - next to the project: `./recording.wav`, or  
   - under **`data/training/`** for the web UI.

**Run the pipeline (train + stream):**

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --model-dir models
```

**Train only (no streaming):**

```bash
PYTHONPATH=. python -m anomaly_monitor.main --train-only --wav ./recording.wav --model-dir models
```

**Static baseline (for comparison reports):**

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --model-dir models --baseline
```

Use a **separate** database for each experiment if you do not want rows mixed:

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --db run_adaptive.db
PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --db run_baseline.db --baseline
```

---

## Part 3 — “Real-time” feel and visualization

**Fast replay (throughput demo):** run without `--wall-clock`.

**Wall-time pacing (~1 s per hop):**

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --model-dir models --wall-clock
```

**Streamlit web app** (recommended — **tutorial inside the app**, **microphone recording** without upload, train, run, charts):

```bash
.venv/bin/streamlit run anomaly_monitor/dashboard.py
```

Requires **Streamlit ≥ 1.40** for in-browser recording (`st.audio_input`). Use **localhost** and allow mic access.

- **Tutorial** tab: full guide + glossary (loads this file). Turn off **Auto-refresh Monitor charts** in the sidebar while reading.  
- **Run** tab: **record** → save to `data/training/recordings/` → **train** → **replay WAV** or **live microphone** to test for **anomalies** (see **Monitor**).  
- **Monitor** tab: charts from **`anomaly_monitor.db`** (same path as sidebar / `--db`).  
- Metrics in the DB refresh about **every 1 s**; **console** summaries stay ~**10 s**.

---

## Part 4 — Drift experiment (for top-tier narrative)

Drift logic needs **enough windows** (roughly **200+** after training before KS can compare two batches of 100). Short clips may **never** trigger adaptation—that is expected.

**Practical recipe:**

1. Concatenate **two** environments in **one** WAV (e.g. quiet speech, then fan noise)—tools: `sox`, Audacity, FFmpeg.  
2. Run **adaptive** vs **`--baseline`** on the **same** file.  
3. Export plots from Streamlit or query SQLite:

```bash
sqlite3 anomaly_monitor.db "SELECT COUNT(*) FROM alerts;"
sqlite3 anomaly_monitor.db "SELECT COUNT(*) FROM drift_events;"
```

4. In the report, tie outcomes to **throughput**, **latency**, and **FAR** from `metrics` and your definition of “normal” segments.

---

## Part 5 — Microphone (optional)

1. Train once from a WAV so `models/` contains `ae.pt`, `pem.pt`, `norm.npz`.  
2. Install **PyAudio** (see `requirements.txt` comment).  
3. Run:

```bash
PYTHONPATH=. python -m anomaly_monitor.main --mic --model-dir models
```

(Requires a working default input device.)

---

## Part 6 — Raspberry Pi / edge (optional)

The brief mentions **Raspberry Pi** and optional **ONNX Runtime**. This repo uses **PyTorch** on CPU by default; ONNX export is **not** wired in. For Pi: copy the project, use a venv, `pip install -r requirements.txt`, prefer short models and smaller `TRAIN_WINDOWS` if memory is tight.

---

## Papers and related work (course list)

These are **suggested reading** for *efficient edge inference* and **not** algorithms you must reproduce:

| Paper | Idea (one line) | Relation to this project |
|-------|-----------------|---------------------------|
| **CACTUS** (MobiSys 2024) | Context-aware switching among small classifiers on IoT | Analogous *spirit*: adapt behavior when the world changes; different mechanism (micro-classifiers vs AE/PEM). |
| **FlexNN** (MobiCom 2024) | Flexible DNN inference on constrained edge devices | High-level: efficient deployment; you could cite for “why we care about latency on Pi.” |
| **Uirapuru** (MobiCom 2025) | Timely video analytics with PTZ / tiling | Scheduling and deadlines under load; optional citation for **real-time** systems narrative. |
| **ARIA** (MobiSys 2025) | Heterogeneous processors for VFMs on mobile | Optional for “heterogeneous edge” discussion; your stack is CPU (+ optional GPU via torch). |

Use them in **Related work** / **Discussion**, not as implementation requirements.

---

## Troubleshooting (short)

| Symptom | Likely cause | What to do |
|--------|----------------|------------|
| `No module named 'anomaly_monitor'` | Wrong cwd / wrong Python | Run from project root; use `.venv/bin/python` and see [README](README.md). |
| `No such file or directory` for WAV | Placeholder path | Use a real path; see [README — Run](README.md). |
| `pip` / `datetime` / `task` errors | Mixed conda + Framework Python | [README — Setup](README.md): recreate venv with **one** Python. |
| Baseline run shows **0 throughput** | Fixed in current code | Old bug: calibration consumed the WAV; update repo or use latest `main.py`. |
| Streamlit import errors | Conda `streamlit` without deps | Use **`.venv/bin/streamlit`** after `pip install -r requirements.txt`. |
| Drift never fires | Audio too short | Use longer WAV or concatenated scenes; see Part 4. |

---

## File map (quick reference)

| Path | Role |
|------|------|
| [`anomaly_monitor/main.py`](anomaly_monitor/main.py) | CLI, training, streaming loop |
| [`anomaly_monitor/config.py`](anomaly_monitor/config.py) | Hyperparameters and paths |
| [`anomaly_monitor/dashboard.py`](anomaly_monitor/dashboard.py) | Streamlit UI |
| [`data/training/`](data/training/) | WAV library for UI |
| [`PRD.md`](PRD.md) | Full product spec |
| [`project_description.md`](project_description.md) | Course brief |

---

## Checklist before you submit

- [ ] Two **unsupervised** scores (AE + PEM) shown or logged.  
- [ ] **Adaptive** run + **`--baseline`** comparison documented with **metrics**.  
- [ ] **Drift** path explained (even if your clip did not trigger it).  
- [ ] **Throughput**, **latency**, **FAR** (or false alarms) reported from **`metrics`** / `alerts`.  
- [ ] **Pipeline** diagram or bullet flow matching Capture → Features → Inference → Alerting → Logging.  
- [ ] Optional: **Streamlit** screenshot; **mic** or **Pi** note if attempted.

Good luck with COMP4901D.
