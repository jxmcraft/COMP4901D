# COMP4901D — Real-time audio anomaly monitoring

This repo ships **two independent Python stacks** for streaming (or file-replay) audio anomaly detection. Pick **one** for your demo unless you are explicitly comparing them.

| Stack | Folder | Typical use |
|-------|--------|-------------|
| **Mel + conv AE (+ optional LSTM predictor)** | [`audio-anomaly-detection/`](audio-anomaly-detection/) | Course mel pipeline, SQLite logs, replay metrics, optional Streamlit log viewer |
| **MFCC + MLP AE + GRU PEM (+ KS drift)** | [`anomaly_monitor/`](anomaly_monitor/) | Alternative pipeline, Streamlit train/run UI, richer drift logic |

Further detail: [PRD.md](PRD.md) (requirements and rubric mapping), [TUTORIAL.md](TUTORIAL.md) (`anomaly_monitor` glossary and tutorial), [audio-anomaly-detection/README.md](audio-anomaly-detection/README.md) (flags and drift tuning).

---

## Contents

1. [Which stack should I run?](#which-stack-should-i-run)
2. [Raspberry Pi: repeat this flow](#raspberry-pi-repeat-this-flow)
3. [Environment setup (all platforms)](#environment-setup-all-platforms)
4. [Walkthrough A: mel pipeline](#walkthrough-a-mel-pipeline-audio-anomaly-detection)
5. [Walkthrough B: MFCC stack](#walkthrough-b-mfcc-stack-anomaly-monitor)
6. [Reference](#reference)

---

## Which stack should I run?

- **Raspberry Pi / headless / smallest moving parts:** use **Walkthrough A** (`audio-anomaly-detection/`). Prefer **offline replay** (`replay_recording_realtime.py`) if the mic is awkward on the device; train on a desktop, then **copy** `weights/autoencoder.pth` and your WAVs to the Pi.
- **Course write-up that emphasizes KS drift + fine-tuning + Streamlit “lab” UI:** use **Walkthrough B** from a laptop (Streamlit in a browser is painful to use purely over SSH unless you port-forward).

---

## Raspberry Pi: repeat this flow

These steps assume **64-bit Raspberry Pi OS** (or another Debian-based ARM64 Linux) and a **USB microphone** (or you skip the mic and use **replay only**).

### 0. System packages (once per SD card)

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git libportaudio2 portaudio19-dev
```

`portaudio19-dev` is needed so `pip install sounddevice` can compile or link against PortAudio for live capture.

### 1. Clone and venv (from any directory you use for projects)

```bash
git clone <YOUR_REPO_URL> COMP4901D
cd COMP4901D
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r audio-anomaly-detection/requirements.txt
```

If **`pip install torch`** is slow or fails on the Pi, install a **CPU** wheel that matches your OS/Python (see [PyTorch — Get Started](https://pytorch.org/get-started/locally/) and choose Linux / Pip / CPU / your Python). Training is heavier than inference; if the Pi runs out of memory, train the autoencoder on a PC and only run **inference** on the Pi.

### 2. Always use this working directory for mel commands

Every script below assumes the shell’s current directory is **`audio-anomaly-detection/`** (paths to `data/`, `weights/`, and `*.db` are relative to that folder).

```bash
cd /path/to/COMP4901D/audio-anomaly-detection
source ../.venv/bin/activate
```

### 3. Put data and weights in place

| What | Where |
|------|--------|
| Normal training WAVs (room tone / “OK” sounds only) | `data/normal/*.wav` |
| Optional test / stress WAVs | `data/anomalous/*.wav` |
| Trained autoencoder | `weights/autoencoder.pth` |
| Optional predictor | `weights/predictor.pth` |

You can record on the Pi with `record_data.py`, or copy WAVs and checkpoints from another machine.

### 4. Minimal end-to-end on the Pi (autoencoder)

Run in order; stop live pipelines with **Ctrl+C**.

```bash
# Still in audio-anomaly-detection/ with venv active

# If you still need a model:
python src/train.py

# Live mic → scores in logs.db (1 s windows, 16 kHz mono)
python src/pipeline.py
```

**Headless / no mic:** replay a file instead (same logic as live, no `sounddevice` capture):

```bash
python src/replay_recording_realtime.py \
  --file data/anomalous/your_clip.wav \
  --duration 30 \
  --no-realtime \
  --db-path logs_replay_pi.db
python src/metrics_report.py --db logs_replay_pi.db
```

### 5. Optional GUI on the Pi

Streamlit binds to localhost by default. From your **laptop**, SSH port-forward then open the URL locally:

```bash
ssh -L 8501:127.0.0.1:8501 pi@<pi-hostname>
# on the Pi:
cd audio-anomaly-detection && source ../.venv/bin/activate
streamlit run src/mel_dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Then on the laptop browser: `http://127.0.0.1:8501`.

### Pi checklist (quick)

- [ ] `cd audio-anomaly-detection` before every `python src/...`
- [ ] Mono **16 kHz** WAVs for training/replay consistency with the code defaults
- [ ] If imports fail: `which python` should be `.venv/bin/python` after `activate`
- [ ] If live capture fails: check `arecord -l` for the USB card index; default device must be the mic you expect

---

## Environment setup (all platforms)

**Repository root** = the folder that contains `audio-anomaly-detection/` and `anomaly_monitor/`.

```bash
cd COMP4901D   # root
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r audio-anomaly-detection/requirements.txt
```

**Also using `anomaly_monitor/` or the root Streamlit app?** Install the root dependencies into the **same** venv:

```bash
pip install -r requirements.txt
```

### Desktop: conda vs system Python

If you use **conda**, run **`conda deactivate`** until `(base)` is gone before `python3 -m venv`. Mixed conda + venv interpreters often break (`datetime` / `xmlrpc` errors). On macOS with **python.org** installed:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
```

Sanity check: `python -c "import sys; print(sys.executable)"` should print the venv path.

### Desktop: microphones

- **`audio-anomaly-detection`:** `sounddevice` → on macOS you may need `brew install portaudio` before `pip install sounddevice`.
- **`anomaly_monitor` live (`--mic`):** often **PyAudio** — on Debian/Ubuntu/Raspberry Pi OS, `portaudio19-dev` plus `pip install pyaudio` (see comments in `requirements.txt`).

---

## Walkthrough A: mel pipeline (audio-anomaly-detection)

**Rule:** from a new terminal, always:

```bash
cd /path/to/COMP4901D/audio-anomaly-detection
source ../.venv/bin/activate
```

### A1 — Record normal baseline (for training)

```bash
python src/record_data.py --duration 120 --type normal --name my_baseline
```

Output: `data/normal/*.wav` (normal sounds **only**).

### A2 — Train autoencoder

```bash
python src/train.py
```

Output: `weights/autoencoder.pth`.

### A3 — Run live detection (autoencoder)

```bash
python src/pipeline.py
```

Output: `logs.db` (SQLite). **Ctrl+C** to stop.

**Static baseline or separate DB** (same session idea, different SQLite file):

```bash
python src/pipeline.py --db logs_adaptive.db
python src/pipeline.py --db logs_static.db --freeze-after-calls 30
python src/pipeline.py --db logs_fixed.db --fixed-threshold 25.0
```

Use **`--fixed-threshold`** *or* **`--freeze-after-calls N`**, not both. **`--no-threshold-delta-log`** silences `[threshold]` lines.

### A4 — Optional: train and run predictor

```bash
python src/train_predictor.py
python src/train_predictor.py --epochs 5    # smoke / faster dev
python src/pipeline_predictor.py
```

Default DB: `logs_predictor.db`. Same static / DB / threshold flags as `pipeline.py`.

### A5 — Offline replay (same processing as live, no mic)

```bash
python src/replay_recording_realtime.py --file data/anomalous/your_clip.wav --duration 30 --no-realtime
python src/replay_recording_realtime_predictor.py --file data/anomalous/your_clip.wav --duration 30 --no-realtime
```

If **`--file`** is omitted, the script picks the newest `*.wav` in `data/anomalous/`. Use **`--db-path`** per experiment.

### A6 — Metrics and AE vs predictor comparison

```bash
python src/metrics_report.py --db logs.db
python src/metrics_report.py --db logs.db --assume-all-normal
python src/metrics_report.py --db logs_adaptive.db --compare-db logs_static.db --assume-all-normal
python src/compare_replay_baselines.py --file path/to.wav --duration 30
```

### A7 — Streamlit mel monitor (scores, KPIs, optional compare DB)

```bash
streamlit run src/mel_dashboard.py
```

Use **Load / refresh** in the sidebar after editing paths. The **Overview** tab shows the same summary metrics as `metrics_report.py` (latency tails, deadline-miss fraction, FAR hint when “assume all-normal” is checked); see [PRD.md](PRD.md) **§9.1**. Optional **Compare SQLite** field for adaptive vs static runs.

### A8 — Tune adaptive threshold (no code edits)

Flags **`--thr-window`**, **`--thr-z`**, **`--thr-min-history`**, **`--thr-ema`**, **`--thr-quantile`**, **`--thr-material-rel`**, **`--thr-material-abs`** work on `pipeline.py`, `pipeline_predictor.py`, and both `replay_recording_realtime*.py`. Details: [audio-anomaly-detection/README.md — Drift experiments](audio-anomaly-detection/README.md#drift-experiments-phase-6).

### A9 — Copy-paste: full retrain then live (Linux / macOS / Pi)

```bash
cd audio-anomaly-detection
source ../.venv/bin/activate
rm -f weights/autoencoder.pth
python src/record_data.py --duration 120 --type normal --name baseline
python src/train.py
python src/pipeline.py
```

**Convention:** do **not** run training from `audio-anomaly-detection/src/` unless you intend paths under `src/data/` and `src/weights/`. Stay in `audio-anomaly-detection/` for the layout this README uses.

---

## Walkthrough B: MFCC stack (anomaly monitor)

**Rule:** commands below are from **repository root** with `PYTHONPATH=.` so `import anomaly_monitor` works.

```bash
cd /path/to/COMP4901D
source .venv/bin/activate
pip install -r requirements.txt    # if not already
```

### B1 — Train + stream from a WAV

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav /path/to/your_audio.wav --model-dir models
```

Mono **16 kHz** WAV. Useful flags: **`--baseline`** (fixed thresholds), **`--max-windows N`**, **`--force-train`**, **`--wall-clock`** (~1 s per hop), **`--db PATH`**, **`--train-only`**.

### B2 — Live microphone (after B1 has produced checkpoints)

```bash
PYTHONPATH=. python -m anomaly_monitor.main --mic --model-dir models
```

### B3 — Streamlit dashboard (laptop-friendly)

```bash
.venv/bin/streamlit run anomaly_monitor/dashboard.py
```

Streamlit **≥ 1.40** for in-browser recording. WAV library: `data/training/`.

### B4 — Smoke test (if present)

```bash
PYTHONPATH=. python scripts/run_sample.py
```

Long clips: consider **UrbanSound8K** / **DCASE**; training length vs `anomaly_monitor/config.py`.

---

## Reference

### Repository layout

| Path | Role |
|------|------|
| `audio-anomaly-detection/requirements.txt` | Mel stack dependencies |
| `audio-anomaly-detection/src/` | `record_data`, `train`, `train_predictor`, `pipeline*`, replay, `metrics_report`, `compare_replay_baselines`, `mel_dashboard`, models, drift, DB |
| `audio-anomaly-detection/data/normal/`, `data/anomalous/` | Training / test WAVs (relative to that folder) |
| `audio-anomaly-detection/weights/` | `autoencoder.pth`, `predictor.pth` (gitignored) |
| `anomaly_monitor/` | MFCC pipeline, KS / adaptation, CLI |
| `requirements.txt` (root) | `anomaly_monitor` + dashboard deps |
| `models/`, `data/training/` | UI / training artifacts for `anomaly_monitor` |
| `record_30s.cmd`, `retrain_from_scratch.cmd` | Windows helpers (venv + `audio-anomaly-detection` cwd) |

### Windows shortcuts

From repo root with **`.venv`** activated:

- **`retrain_from_scratch.cmd [seconds] [name]`** — clears prior normal WAVs and `autoencoder.pth`, records baseline, runs `train.py`.
- **`record_30s.cmd [name]`** — 30 s recording into `data/anomalous/`.

### Audio / logging defaults (mel stack)

- Sample rate **16 kHz**, mono; live and replay use **1 s** chunks.
- `*.db` SQLite logs are gitignored.

### Course artifacts

- Rubric: [`judging_criteria.png`](judging_criteria.png)
- Brief: `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf`
- Module README: [`audio-anomaly-detection/README.md`](audio-anomaly-detection/README.md)
