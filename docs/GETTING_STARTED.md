# Getting Started

## Prerequisites

- **Python 3.10+** on Windows, macOS, or Linux
- **Terminal/Command line** comfort
- **Git** (for cloning)
- Optional: **USB microphone** (for live capture)

## Environment Setup

### Step 1: Clone & Create Virtual Environment

```bash
cd /path/to/your/projects
git clone <repo-url> COMP4901D
cd COMP4901D

# Create virtual environment
python3 -m venv .venv

# Activate (choose your OS)
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (cmd.exe):
.venv\Scripts\activate.bat
```

**Tip:** Use VS Code's Python interpreter selector (Ctrl+Shift+P → "Select Interpreter") to avoid manual activation.

### Step 2: Install Dependencies

```bash
# For mel pipeline only
pip install -r src/mel_pipeline/requirements.txt

# For MFCC pipeline (requires root dependencies too)
pip install -r requirements.txt
pip install -r src/mel_pipeline/requirements.txt  # Recommended for audio stack

# Or from pyproject.toml (if using Poetry/pip 21.3+)
pip install -e .  # Installs in editable mode
pip install -e ".[dev]"  # Includes pytest, black, etc.
```

### Step 3: Troubleshoot System Dependencies

**macOS (Homebrew):**
```bash
brew install portaudio
pip install pyaudio  # If using mic in MFCC pipeline
```

**Linux (Debian/Ubuntu/Raspberry Pi OS):**
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip libportaudio2 portaudio19-dev
# If PortAudio fails:
pip install --no-binary :all: sounddevice
```

**Windows:** Usually just works; if `sounddevice` fails, download Visual C++ build tools.

## Choose Your Stack

### Stack 1: Mel Pipeline (Recommended for grading)

**Best for:**
- Production deployment
- Raspberry Pi
- Simplest implementation
- Course submission (fewer moving parts)

**Working directory:** Always `cd src/mel_pipeline/` before running scripts.

**First run:**
```bash
cd src/mel_pipeline

# 1. Record 120 seconds of "normal" audio
python src/record_data.py --duration 120 --type normal --name baseline
# Output: data/normal/baseline_*.wav

# 2. Train autoencoder
python src/train.py
# Output: weights/autoencoder.pth

# 3. Live detection (press Ctrl+C to stop)
python src/pipeline.py
# Output: logs.db (SQLite)

# 4. View metrics
python src/metrics_report.py --db logs.db
```

**Next: Try replay** (no mic needed):
```bash
# Replay a WAV file through the pipeline
python src/replay_recording_realtime.py \
  --file data/normal/baseline_0.wav \
  --duration 30 \
  --no-realtime

# View results
python src/metrics_report.py --db logs_replay.db
```

**UI Dashboard:**
```bash
streamlit run src/mel_dashboard.py
# Open browser to http://localhost:8501
```

### Stack 2: MFCC Pipeline (Recommended for research)

**Best for:**
- Detailed drift analysis
- Interactive Streamlit UI
- Comparing two distinct models (AE vs GRU PEM)
- Understanding KS statistical drift detection

**Working directory:** Always run from **project root** with `PYTHONPATH=.`.

**First run:**
```bash
# From project root
cd ..  # Back to COMP4901D if you're in src/mel_pipeline/

# 1. Quick smoke test
PYTHONPATH=. python scripts/run_sample.py

# 2. Record training data (at least 49 seconds)
python -c "import sounddevice, soundfile as sf, numpy as np; \
  print('Recording...'); \
  audio = sounddevice.rec(int(120 * 16000), samplerate=16000, channels=1, dtype='int16'); \
  sounddevice.wait(); \
  sf.write('my_baseline.wav', audio, 16000); \
  print('Saved to my_baseline.wav')"

# 3. Train and run pipeline
PYTHONPATH=. python -m src/mfcc_pipeline.main --wav my_baseline.wav --model-dir models

# 4. View metrics
sqlite3 src/mfcc_pipeline.db "SELECT COUNT(*) FROM inferences; SELECT COUNT(*) FROM alerts;"
```

**Interactive UI:**
```bash
streamlit run src/mfcc_pipeline/dashboard.py
# Open browser to http://localhost:8501
# - Use "Run" tab to record, train, and replay
# - Use "Monitor" tab to see live charts
```

## Demo Workflows

### 5-Minute Demo

**Mel pipeline:**
```bash
cd src/mel_pipeline
python src/replay_recording_realtime.py \
  --file data/normal/example.wav \
  --duration 20 \
  --no-realtime
python src/metrics_report.py --db logs_replay.db
streamlit run src/mel_dashboard.py &
# Open http://localhost:8501 to see charts
```

### Complete Drift Experiment (30 minutes)

1. **Environment A:** Record quiet room (120 s)
2. **Train:** `python src/train.py`
3. **Environment B:** Create a "different" audio file (e.g., add fan noise)
4. **Adaptive run:** `python src/replay_recording_realtime.py --file env_b.wav --db adaptive.db`
5. **Static run:** `python src/replay_recording_realtime.py --file env_b.wav --db static.db --freeze-after-calls 30`
6. **Compare:** `python src/metrics_report.py --db adaptive.db --compare-db static.db --assume-all-normal`
7. **Visualize:** Open `mel_dashboard.py`, load `adaptive.db`, use Compare field for `static.db`

## Raspberry Pi Setup

### System Setup (once per SD card)

```bash
# Use 64-bit Raspberry Pi OS
sudo apt update && sudo apt install -y python3-venv python3-pip git portaudio19-dev

# Clone repo
git clone <url> COMP4901D && cd COMP4901D
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r src/mel_pipeline/requirements.txt
```

### Deploy Pre-Trained Model

On your **desktop:**
```bash
cd src/mel_pipeline
python src/train.py
# Copy the resulting weights/autoencoder.pth to Pi
scp weights/autoencoder.pth pi@<hostname>:~/COMP4901D/src/mel_pipeline/weights/
scp weights/predictor.pth pi@<hostname>:~/COMP4901D/src/mel_pipeline/weights/  # Optional
```

On **Raspberry Pi:**
```bash
cd ~/COMP4901D/src/mel_pipeline
source ../.venv/bin/activate

# Live detection (if USB mic attached)
python src/pipeline.py

# Or offline replay (no mic needed)
python src/replay_recording_realtime.py --file data/normal/sample.wav --duration 30 --no-realtime
```

## Common Issues & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: No module named 'src/mfcc_pipeline'` | Wrong working dir | Use `PYTHONPATH=.` from project root |
| `No such file or directory: 'data/normal/'` | Wrong working dir for mel | `cd src/mel_pipeline/` first |
| `sounddevice` import fails | PortAudio missing | `brew install portaudio` (macOS) or `sudo apt install portaudio19-dev` (Linux) |
| `.venv` not auto-activating | VS Code not configured | Ctrl+Shift+P → Select Interpreter → choose `.venv` |
| `Permission denied` (macOS/Linux) | Script not executable | `chmod +x script.py` (usually not needed) |
| Model file `*.pth` not found | Train first | Run `python src/train.py` before inference |
| Port 8501 in use | Another Streamlit running | `lsof -i :8501` and kill process, or use `--server.port 8502` |

## Next Steps

1. **Understand the concepts:** Read [docs/learning.md](learning.md) (10 min)
2. **Review the rubric:** Read [docs/PRD.md](PRD.md) § 2 & 6 (20 min)
3. **Pick a stack:** Choose mel or MFCC and run the full demo
4. **Prepare your report:** Capture screenshots of metrics and charts
5. **Optional:** Experiment with drift tuning flags (see stack-specific READMEs)

---

**Questions?** Check [docs/TUTORIAL.md](TUTORIAL.md) for glossary and detailed workflows.
