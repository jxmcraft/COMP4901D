# COMP4901D — Real-time anomaly monitoring (streaming audio)

End-to-end pipeline: sliding windows → MFCC/spectral features → autoencoder + GRU prediction-error scores → adaptive thresholds → optional KS drift detection, performance monitoring, and fine-tuning. Metrics and events go to SQLite.

**New to the project?** Start with **[TUTORIAL.md](TUTORIAL.md)** — step-by-step guide, **glossary**, mapping to the course brief, and evaluation-tier checklist.

See also [PRD.md](PRD.md) and [project_description.md](project_description.md).

## Setup

If you use **conda**, run **`conda deactivate`** until the prompt no longer shows `(base)` before creating the venv. Otherwise `python3` may point at Anaconda, and the venv can load the wrong `_datetime` extension; that breaks `pip` with errors like `AttributeError: 'datetime.datetime' object has no attribute 'task'` inside `xmlrpc/client.py`.

Use a **single** Python install for the venv (Homebrew, python.org, or conda—not a mix). To force **python.org** on macOS:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
```

If a broken `.venv` already exists, remove it and recreate:

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -c "import _datetime; print(_datetime.__file__)"
pip install -r requirements.txt
```

The printed `_datetime` path should match the same Python family you used to create the venv (e.g. `.../Python.framework/.../lib-dynload/...`, not a different distro under `/opt/anaconda3/...` unless you intentionally use conda-only).

**Live microphone (`--mic` / dashboard section 4)** needs **PyAudio** in the project venv. On **macOS**, install PortAudio first, then the wheel can build or link correctly:

```bash
brew install portaudio
.venv/bin/pip install pyaudio
```

If you prefer, uncomment `pyaudio` in `requirements.txt` after PortAudio is installed. Restart Streamlit after installing so the child process sees the same environment.

## Run

**`--wav` must be a real file on your machine** (the path below is only an example—replace it, e.g. `~/Downloads/my_clip.wav`).

Train (or load) models from a **mono 16 kHz PCM WAV**, then stream from the same file:

```bash
PYTHONPATH=. python -m anomaly_monitor.main --wav /absolute/or/relative/path/to/your_audio.wav --model-dir models
```

- **`--baseline`**: fixed thresholds from an initial calibration pass; no drift adaptation.
- **`--max-windows N`**: stop after N windows (testing).
- **`--force-train`**: retrain even if checkpoints exist.
- **`--mic`**: live input (requires existing `models/ae.pt`, `pem.pt`, and `models/norm.npz` from a prior `--wav` run).
- **`--wall-clock`**: wait about `STEP_SEC` (1 s) between windows so wall time matches the sliding-window hop—use with the dashboard for a live-looking demo. File replay is otherwise as fast as the CPU allows.
- **`--db PATH`**: SQLite output path (default `anomaly_monitor.db`). Use the same path in the dashboard.
- **`--train-only`**: train AE/PEM from `--wav`, save under `--model-dir`, then exit (no streaming). Used by the web UI and for quick retraining.

### Training folder

Put WAVs under **`data/training/`** (see [data/training/README.md](data/training/README.md)). The Streamlit **Run** tab lists these files; uploads are stored under `data/training/uploads/`.

### Web UI (Streamlit) — tutorial, mic recording, train, monitor

From the **project root** (Streamlit **≥ 1.40** for browser recording):

```bash
.venv/bin/streamlit run anomaly_monitor/dashboard.py
```

The app adds the repo to `sys.path` automatically. Use the same venv as `pip install -r requirements.txt`.

- **Tutorial** tab: in-browser copy of [TUTORIAL.md](TUTORIAL.md) (glossary + course mapping). Disable **Auto-refresh Monitor charts** in the sidebar while reading.  
- **Learn**: in-browser **`TUTORIAL.md`**.  
- **Run**: browser **record** → **train** → **replay WAV** or **live microphone** (needs **PyAudio**). Optional upload.  
- **Monitor**: scores, **throughput and latency** (separate charts), **FAR** for AE and PEM (two lines — expected). Match the sidebar DB path to `--db` if you use the CLI.

CLI-only demo:  
`PYTHONPATH=. python -m anomaly_monitor.main --wav ./recording.wav --model-dir models --wall-clock`

**No WAV handy?** Smoke test (builds a short synthetic clip in a temp directory):

```bash
PYTHONPATH=. python scripts/run_sample.py
```

## Data

For real experiments, use **UrbanSound8K**, **DCASE**, or similar; WAV length must cover training windows: at least `(TRAIN_WINDOWS - 1) * STEP_SEC + WINDOW_SEC` seconds (see `anomaly_monitor/config.py`). Copy clips into `data/training/` for the web UI.
