# Learning guide — COMP4901D real-time audio anomaly monitoring

This page is for **undergraduate computer science** readers who want a fast mental model of **what runs**, **which libraries matter**, and **what concepts** the code illustrates. It does not replace the full specs: use [README.md](README.md) to run things, [PRD.md](PRD.md) for requirements and metrics (**§9.1** catalogue), and [TUTORIAL.md](TUTORIAL.md) for the MFCC / `anomaly_monitor` walkthrough.

---

## 1. What this repository is

You get **two separate Python projects** in one repo:

| Stack | Folder | In one sentence |
|-------|--------|-----------------|
| **Mel pipeline** | [`audio-anomaly-detection/`](audio-anomaly-detection/) | Log-mel spectrograms → **convolutional autoencoder** (and optional **LSTM** next-frame predictor) → **adaptive threshold** → **SQLite** logs; Streamlit **mel monitor**. |
| **MFCC pipeline** | [`anomaly_monitor/`](anomaly_monitor/) | Classic audio features (MFCC + spectral stats) → **MLP autoencoder** + **GRU prediction-error** model → optional **KS drift** and fine-tuning → SQLite; Streamlit **lab UI**. |

They share the *theme* (streaming, anomalies, drift, metrics) but **not** the same code paths, databases, or feature format. Pick one stack to learn first; the mel folder matches most of [PRD.md](PRD.md) sections 1–12.

---

## 2. Frameworks and libraries (why each is here)

| Role | Libraries | What students should take away |
|------|-----------|----------------------------------|
| **Deep learning** | **PyTorch** (`torch`, `torchaudio` in mel [`requirements.txt`](audio-anomaly-detection/requirements.txt)) | Models are `nn.Module`s; training uses tensors and autograd; inference in pipelines is `torch.no_grad()`. |
| **Numerics** | **NumPy**, **SciPy** | Vectorized stats (means, percentiles) for thresholds and metrics. |
| **Audio / DSP** | **Librosa** (load, resample, mel), **soundfile** (root stack) | Real audio is sampled waveforms; features turn waves into **fixed-size vectors or spectrograms** the network can eat. |
| **Live capture** | **sounddevice** (mel mic), optional **PyAudio** (`anomaly_monitor` mic — see comments in [requirements.txt](requirements.txt)) | Bridges OS audio devices to Python; needs correct sample rate (here **16 kHz** mono). |
| **Persistence** | **SQLite** (stdlib `sqlite3`) | Each window becomes a **row**: score, threshold, alert flag, latency, etc. Easy to plot and to compute rubric-style metrics offline. |
| **Dashboards** | **Streamlit**, **Pandas** | Quick web UI: load DB, show KPIs and charts without building a separate front end. |
| **Progress / plots** | **tqdm**, **matplotlib** (mel) | Training feedback; optional spectrogram plots during dev. |
| **Optional runtime** | **onnxruntime** (listed in mel requirements) | [ONNX](https://onnx.ai/) is a **portable model format**; **this repo does not yet export training checkpoints to ONNX** in the training scripts (see [PRD.md](PRD.md) Phase 7). The dependency is there for future or local experiments. |

---

## 3. Core ideas (vocabulary)

- **Unsupervised anomaly detection** — The model is trained mostly on **normal** data. At run time, **high error** or **unexpected dynamics** → high **anomaly score**. There is no per-window “label column” in the live loop.
- **AE (autoencoder)** — Compress input and reconstruct it; **reconstruction loss** (e.g. MSE) is the score. Normal sounds reconstruct well; odd sounds often do not.
- **PEM / prediction-error model** — Predict the **next** feature step from past steps; **prediction MSE** is the score. Surprising futures get high error.
- **Drift** — The world changes (new room noise). Without adaptation, thresholds trained on yesterday’s “normal” may **false-alarm** today. This repo shows two styles: **EMA adaptive threshold** on scores (mel, [`drift_monitor.py`](audio-anomaly-detection/src/drift_monitor.py)) vs **statistical KS + adaptation** (MFCC, [`anomaly_monitor/drift_detector.py`](anomaly_monitor/drift_detector.py)).
- **FAR (false alarm rate)** — In reports, you need a **protocol** (e.g. “this clip was all normal”). The code can print a **FAR hint** when you opt in (`--assume-all-normal` or the mel dashboard checkbox); see [PRD.md](PRD.md) §9.1 for limits.
- **Latency / throughput** — **Latency** here is per-window **processing time** (ms). **Throughput** can be derived from log timestamps; for batched replay, read PRD §9.1 so you do not misinterpret numbers.

---

## 4. What the code does (high-level map)

### Mel stack (`audio-anomaly-detection/`)

1. **Record** normal (and optional test) WAVs — [`record_data.py`](audio-anomaly-detection/src/record_data.py)  
2. **Train** AE and optionally predictor — [`train.py`](audio-anomaly-detection/src/train.py), [`train_predictor.py`](audio-anomaly-detection/src/train_predictor.py)  
3. **Run** live or replay — [`pipeline.py`](audio-anomaly-detection/src/pipeline.py), [`pipeline_predictor.py`](audio-anomaly-detection/src/pipeline_predictor.py), [`replay_recording_realtime.py`](audio-anomaly-detection/src/replay_recording_realtime.py)  
4. **Threshold** — [`drift_monitor.py`](audio-anomaly-detection/src/drift_monitor.py); CLI tuning via [`cli_threshold.py`](audio-anomaly-detection/src/cli_threshold.py)  
5. **Log** — [`db_logger.py`](audio-anomaly-detection/src/db_logger.py) → table `anomaly_logs`  
6. **Analyze / visualize** — [`metrics_report.py`](audio-anomaly-detection/src/metrics_report.py), [`mel_dashboard.py`](audio-anomaly-detection/src/mel_dashboard.py), [`compare_replay_baselines.py`](audio-anomaly-detection/src/compare_replay_baselines.py)

### MFCC stack (`anomaly_monitor/`)

- Entry point: [`anomaly_monitor/main.py`](anomaly_monitor/main.py) (CLI: train, stream WAV, optional mic).  
- UI: [`anomaly_monitor/dashboard.py`](anomaly_monitor/dashboard.py).  
- Concepts and glossary: [TUTORIAL.md](TUTORIAL.md).

### End-to-end data flow (mel pipeline)

```mermaid
flowchart LR
  subgraph input [Input]
    Mic[Microphone_or_WAV]
  end
  subgraph feat [Features]
    Mel[Log_mel_spectrogram]
  end
  subgraph model [Model]
    Net[ConvAE_or_LSTM_predictor]
  end
  subgraph decide [Decision]
    Thr[AdaptiveThreshold]
  end
  subgraph out [Output]
    DB[(SQLite_anomaly_logs)]
    UI[Streamlit_optional]
  end
  Mic --> Mel --> Net --> Thr --> DB
  DB --> UI
```

---

## 5. Suggested hands-on path (order matters)

1. **Environment** — Follow [README.md](README.md) “Setup”: create a venv, `pip install -r audio-anomaly-detection/requirements.txt`. Avoid mixing conda and venv Python (README explains why).  
2. **Train once** — `cd audio-anomaly-detection`, record a short normal clip, run `python src/train.py`.  
3. **Replay** — Run `python src/replay_recording_realtime.py --no-realtime --duration 30` so you do not fight the microphone yet.  
4. **Metrics** — `python src/metrics_report.py --db <your.db>`; re-run with `--assume-all-normal` on a normal-only clip and read the FAR hint caveats in PRD §9.1.  
5. **Static comparison** — Repeat replay with `--freeze-after-calls` or `--fixed-threshold` and a **second** DB; use `--compare-db` or the mel dashboard **Compare SQLite** field.  
6. **Dashboard** — `streamlit run src/mel_dashboard.py`: read **Overview** first, then other tabs.  
7. **Stretch** — Skim [PRD.md](PRD.md) Phase 7 (ONNX / Pi): understand what would change if inference moved off PyTorch.

---

## 6. Prerequisites

- **Python 3.10+**, comfortable using a **terminal** and a **virtual environment**.  
- **Very light** linear algebra (vectors, means, standard deviation) helps for thresholds and losses.  
- No course grade is implied by this file; rubric image: [`judging_criteria.png`](judging_criteria.png).

---

## 7. Further reading (in-repo)

| Document | Use it when you want… |
|----------|------------------------|
| [README.md](README.md) | Copy-paste commands, Pi flow, both stacks. |
| [PRD.md](PRD.md) | Formal behavior, rubric alignment, **§9.1** metric definitions. |
| [TUTORIAL.md](TUTORIAL.md) | Glossary and MFCC / `anomaly_monitor` narrative. |
| [audio-anomaly-detection/README.md](audio-anomaly-detection/README.md) | Flags, drift tuning (`--thr-*`), replay tips. |
| Course brief (PDF) | `Project_2_Real-Time_Anomaly_Monitor_for_Signals_with_Alerting_and_Drift_Handling.pdf` |

If something in code and PRD disagree, treat **PRD + instructor** as authoritative for the course; treat **README** as the default run path for this repository.
