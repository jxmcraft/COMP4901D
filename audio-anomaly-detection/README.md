# Audio Anomaly Detection (Refactored Overview)

This project detects audio anomalies in real time using two scoring approaches:

1. Autoencoder reconstruction error (`src/pipeline.py`)
2. Frame prediction error (`src/pipeline_predictor.py`)

## Repository Layout

- `data/normal/`: normal baseline recordings used for training
- `data/anomalous/`: anomaly clips used for replay testing
- `weights/autoencoder.pth`: trained autoencoder weights
- `weights/predictor.pth`: trained predictor weights
- `src/features.py`: mel-spectrogram extraction and fixed-width shaping
- `src/drift_monitor.py`: adaptive threshold with drift-safe history updates
- `src/cli_threshold.py`: shared `--thr-*` CLI defaults and `AdaptiveThreshold` construction (PRD Phase 6)
- `src/db_logger.py`: SQLite logger for score/threshold/alert/latency
- `src/record_data.py`: CLI tool for recording wav samples
- `src/train.py`: autoencoder training pipeline
- `src/train_predictor.py`: predictor training pipeline
- `src/replay_recording_realtime.py`: offline wav replay through autoencoder pipeline
- `src/replay_recording_realtime_predictor.py`: offline wav replay through predictor pipeline
- `src/metrics_report.py`: CLI summaries from SQLite (`latency`, `throughput`, alerts; optional adaptive vs static table)
- `src/compare_replay_baselines.py`: same WAV through AE + predictor replay, side-by-side metrics
- `src/mel_dashboard.py`: Streamlit mel monitor — tabbed charts + KPIs from `metrics_report.summarize_db` (PRD **§9.1**); optional second DB compare, CSV export (`streamlit run src/mel_dashboard.py` from this folder)
- `src/models/autoencoder.py`: convolutional autoencoder model
- `src/models/predictor.py`: LSTM-based next-frame predictor model

## Typical Workflow

1. Record baseline normal data:
   - `python src/record_data.py --duration 120 --type normal --name baseline`
2. Train one or both models:
   - `python src/train.py`
   - `python src/train_predictor.py`
3. Run live inference:
   - `python src/pipeline.py`
   - `python src/pipeline_predictor.py`
4. Replay an anomaly clip for controlled testing:
   - `python src/replay_recording_realtime.py --duration 30`
   - `python src/replay_recording_realtime_predictor.py --duration 30`
   - Static baselines: add `--fixed-threshold <float>` **or** `--freeze-after-calls N` (mutually exclusive), optional `--db-path` per run.
5. Metrics / comparisons (from `audio-anomaly-detection/` cwd):
   - `python src/metrics_report.py --db logs.db`
   - Adaptive vs static table: `python src/metrics_report.py --db logs_adaptive.db --compare-db logs_static.db --assume-all-normal`
   - Same WAV, both models: `python src/compare_replay_baselines.py --file path/to.wav --duration 30`
6. **Streamlit mel monitor:** `streamlit run src/mel_dashboard.py` — sidebar **Load / refresh**; Overview KPIs match `metrics_report.py`; see repo **PRD.md §9.1** for metric definitions (default primary DB `logs.db`)

## Drift experiments (Phase 6)

**Train in environment A, stress-test B:** use `record_data.py` (or copy WAVs) so **`data/normal/`** reflects only A’s “normal,” then `train.py` / `train_predictor.py`. Capture B as a separate WAV under **`data/anomalous/`** (or a long concatenated A→B file) and run **replay** so scoring is reproducible without retraining. Use a **fresh `--db-path`** per experiment so runs stay comparable.

**Tune adaptive behavior** (ignored when `--fixed-threshold` is set): all of `pipeline.py`, `pipeline_predictor.py`, `replay_recording_realtime.py`, and `replay_recording_realtime_predictor.py` accept:

| Flag | Role |
|------|------|
| `--thr-window N` | Rolling max length of accepted-normal scores (`window_size`) |
| `--thr-z Z` | `z_multiplier` on std about the mean |
| `--thr-min-history N` | Windows before the full adaptive rule applies |
| `--thr-ema A` | EMA smoothing of the target threshold |
| `--thr-quantile Q` | High quantile guard blended into the target |
| `--thr-material-rel R` | Log `[threshold]` when relative change ≥ R |
| `--thr-material-abs D` | Log `[threshold]` when absolute change ≥ D |

Defaults match the previous hard-coded presets (**AE:** lower `z`, tighter quantile; **predictor:** higher `z` / quantile). Example: stricter AE sensitivity — `python src/replay_recording_realtime.py --file data/anomalous/noisy.wav --duration 60 --no-realtime --thr-z 1.2 --thr-quantile 0.92`.

## Output Logs

- `pipeline.py` logs to `logs.db`
- `pipeline_predictor.py` logs to `logs_predictor.db`
- Replay scripts log to separate replay-specific db files

Each log row stores:
- timestamp
- anomaly score
- current threshold
- alert flag
- processing latency (ms)
- `run_mode` (`adaptive`, `static_fixed`, or `static_frozen`) when using current `db_logger` schema
