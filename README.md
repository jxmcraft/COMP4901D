# COMP4901D — Real-time audio anomaly monitoring

This repository contains **two** runnable stacks:

1. **`audio-anomaly-detection/`** — Streaming mic or replay → **log-mel** features → **convolutional autoencoder** (reconstruction error) and optional **LSTM next-frame predictor** (`pipeline.py` / `pipeline_predictor.py`), **adaptive thresholds**, SQLite logging.
2. **`anomaly_monitor/`** — Sliding windows → **MFCC/spectral** features → **MLP AE + GRU PEM** scores → optional **KS drift**, performance monitoring, fine-tuning; **Streamlit** dashboard and CLI (`python -m anomaly_monitor.main`).

See [PRD.md](PRD.md) (rubric alignment and `audio-anomaly-detection/` inventory), [TUTORIAL.md](TUTORIAL.md) (glossary and `anomaly_monitor` mapping), and [project_description.md](project_description.md) if present.

## Repository layout

| Path | Purpose |
|------|---------|
| `audio-anomaly-detection/requirements.txt` | Dependencies for the mel / conv-AE pipelines |
| `audio-anomaly-detection/src/` | `record_data.py`, `train.py`, `train_predictor.py`, `pipeline.py`, `pipeline_predictor.py`, features, models, drift, DB logger, replay scripts |
| `audio-anomaly-detection/data/normal/`, `data/anomalous/` | Training / test WAVs (relative to that folder) |
| `audio-anomaly-detection/weights/` | Checkpoints (`autoencoder.pth`, `predictor.pth`) — gitignored |
| `anomaly_monitor/` | MFCC pipeline, dashboard, KS/adaptation modules |
| `requirements.txt` (root) | Dependencies for `anomaly_monitor` (if used) |
| `models/`, `data/training/` | Checkpoints and UI training data for `anomaly_monitor` / Streamlit |
| `record_30s.cmd`, `retrain_from_scratch.cmd` | Windows helpers (assume venv + `audio-anomaly-detection` cwd) |

## Setup

From the **repository root**:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r audio-anomaly-detection/requirements.txt
```

If you use **`anomaly_monitor`** or the root Streamlit app, also install the **root** `requirements.txt` (same venv).

If you use **conda**, run **`conda deactivate`** until `(base)` is gone before creating the venv. Otherwise `python3` may point at Anaconda and break the venv (e.g. `AttributeError` around `datetime` / `xmlrpc`). Use one Python family consistently. On macOS, to force **python.org**:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
```

Sanity check after activate: `python -c "import _datetime; print(_datetime.__file__)"` — the path should match the interpreter you used.

**Microphone:** `audio-anomaly-detection` uses **sounddevice** (install **PortAudio** first on macOS: `brew install portaudio` if `pip install` fails). **`anomaly_monitor`** live mode uses **PyAudio**:

```bash
brew install portaudio
.venv/bin/pip install pyaudio
```

(Uncomment `pyaudio` in the relevant `requirements.txt` if needed.)

---

## A — `audio-anomaly-detection/` (mel + conv AE + predictor)

Always **`cd audio-anomaly-detection`** so `data/`, `weights/`, and DB paths resolve. Scripts use paths **relative to the current working directory**.

### 1. Record “normal” audio (baseline)

```bash
python src/record_data.py --duration 120 --type normal --name my_baseline
```

WAVs go under `data/normal/`. Train the autoencoder on **normal** clips only.

### 2. Train the autoencoder

```bash
python src/train.py
```

Writes **`weights/autoencoder.pth`** (needs at least one `.wav` in `data/normal/`).

### 3. Run live reconstruction pipeline

```bash
python src/pipeline.py
```

Loads `weights/autoencoder.pth`, **1 s** mic chunks, logs to **`logs.db`** in the current directory. Stop with **Ctrl+C**.

### 4. Optional: prediction-error model

```bash
python src/train_predictor.py
python src/pipeline_predictor.py
```

### Windows shortcuts

From repo root, with **`.venv`** activated:

- **`retrain_from_scratch.cmd [seconds] [name]`** — clears prior normal WAVs and `autoencoder.pth`, records baseline, runs `train.py`.
- **`record_30s.cmd [name]`** — 30 s recording into **`data/anomalous/`**.

### macOS / Linux full retrain example

```bash
cd audio-anomaly-detection
source ../.venv/bin/activate
rm -f weights/autoencoder.pth
python src/record_data.py --duration 120 --type normal --name baseline
python src/train.py
python src/pipeline.py
```

**Notes:** Sample rate **16 kHz**, mono; live chunk **1 s**. **`logs.db`** is gitignored. Running with **`cwd` = `src/`** makes the code use `src/data/` and `src/weights/` — stick to one convention.

---

## B — `anomaly_monitor/` (MFCC + AE/PEM + optional Streamlit)

Install root **`requirements.txt`** if not already. Train (or load) from a **mono 16 kHz** WAV, then stream:

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav /path/to/your_audio.wav --model-dir models
```

Useful flags:

- **`--baseline`** — fixed thresholds; no drift adaptation.
- **`--max-windows N`** — stop after N windows.
- **`--force-train`** — retrain even if checkpoints exist.
- **`--mic`** — live input (needs `models/ae.pt`, `pem.pt`, `models/norm.npz` from a prior `--wav` run).
- **`--wall-clock`** — ~1 s between windows for a live-paced demo.
- **`--db PATH`** — SQLite (default `anomaly_monitor.db`).
- **`--train-only`** — train from `--wav`, save under `--model-dir`, exit.

Put WAVs under **`data/training/`** for the UI; uploads go to `data/training/uploads/` (see `data/training/README.md` if present).

**Streamlit** (project root, Streamlit **≥ 1.40** for browser recording):

```bash
.venv/bin/streamlit run anomaly_monitor/dashboard.py
```

**Smoke test** without a WAV (if `scripts/run_sample.py` exists):

```bash
PYTHONPATH=. python scripts/run_sample.py
```

For long experiments, use **UrbanSound8K**, **DCASE**, or similar; ensure WAV length covers training windows (see `anomaly_monitor/config.py`).

---

## Course artifacts

- Rubric: [`judging_criteria.png`](judging_criteria.png)
- Brief: `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
- Module README: [`audio-anomaly-detection/README.md`](audio-anomaly-detection/README.md)
