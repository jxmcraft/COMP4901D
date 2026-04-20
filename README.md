# COMP4901D — Real-time audio anomaly monitoring

Streaming microphone input → mel-spectrogram features → **convolutional autoencoder** (reconstruction error as anomaly score) with an **adaptive threshold** and **SQLite logging**. An optional **frame predictor** path adds `train_predictor.py` and `pipeline_predictor.py`.

Main code lives in **`audio-anomaly-detection/`**.

## Repository layout

| Path | Purpose |
|------|--------|
| `audio-anomaly-detection/requirements.txt` | Python dependencies |
| `audio-anomaly-detection/src/` | Source: `record_data.py`, `train.py`, `train_predictor.py`, `pipeline.py`, `pipeline_predictor.py`, models, features, drift, DB logger |
| `audio-anomaly-detection/data/normal/` | Training clips (**normal** baseline only) |
| `audio-anomaly-detection/data/anomalous/` | Optional recordings labeled anomalous (e.g. tests) |
| `audio-anomaly-detection/weights/` | Saved checkpoints (`autoencoder.pth`, `predictor.pth`) — gitignored |
| `record_30s.cmd` | Windows helper: 30 s **anomalous** recording via `record_data.py` |
| `retrain_from_scratch.cmd` | Windows helper: record baseline → `train.py` (fresh normal data + autoencoder) |

Scripts use paths **relative to the current working directory**. The `.cmd` helpers assume the shell’s cwd is **`audio-anomaly-detection`** when invoking `src\…` (they `pushd` there). **Do the same on macOS/Linux:** run the commands below from **`audio-anomaly-detection`**, not from `src/`, so `data/` and `weights/` line up with `train.py` / `pipeline.py`.

## Setup

From the **repository root** (parent of `audio-anomaly-detection`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r audio-anomaly-detection/requirements.txt
```

You need a working **microphone** and **PortAudio** for `sounddevice` (e.g. macOS: `brew install portaudio` if `pip install` fails).

## Typical workflow

Always **`cd audio-anomaly-detection`** first.

### 1. Record “normal” audio (baseline)

```bash
python src/record_data.py --duration 120 --type normal --name my_baseline
```

WAVs are written under `data/normal/`. Use **only normal** sounds here for training the autoencoder.

### 2. Train the autoencoder

```bash
python src/train.py
```

Writes **`weights/autoencoder.pth`**. Requires at least one `.wav` in `data/normal/`.

### 3. Run the live anomaly pipeline (reconstruction error)

```bash
python src/pipeline.py
```

Loads `weights/autoencoder.pth`, captures the mic in **1 s** chunks, logs scores to **`logs.db`** in the current directory. Stop with **Ctrl+C**.

### 4. Optional: prediction-error model

```bash
python src/train_predictor.py    # needs data in data/normal/
python src/pipeline_predictor.py # needs weights/predictor.pth
```

## Windows shortcuts

From the repo root, with **`.venv`** already created and dependencies installed:

- **`retrain_from_scratch.cmd [seconds] [name]`** — clears previous normal WAVs and `autoencoder.pth`, records new baseline, runs `train.py`.
- **`record_30s.cmd [name]`** — 30 s recording into **`data/anomalous/`** (for experiments; not used by `train.py`).

These call `.venv\Scripts\python.exe` and `audio-anomaly-detection\src\record_data.py` / `train.py` with the correct working directory.

## macOS / Linux equivalents

Example full retrain from the repo root:

```bash
cd audio-anomaly-detection
source ../.venv/bin/activate
rm -f weights/autoencoder.pth
# optional: rm -f data/normal/*.wav
python src/record_data.py --duration 120 --type normal --name baseline
python src/train.py
python src/pipeline.py
```

## Notes

- **Sample rate** is **16 kHz**, mono; chunk length in the live pipelines is **1 second**.
- **`logs.db`** (SQLite) is created when you run a pipeline; `*.db` is listed in `.gitignore`.
- If you run `train.py` or `pipeline.py` with **`cwd` = `src/`**, the code will look for **`src/data/normal`** and **`src/weights/`** instead — that works but differs from the `.cmd` layout. Pick one convention and stick to it.
