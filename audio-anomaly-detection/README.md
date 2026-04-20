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
- `src/db_logger.py`: SQLite logger for score/threshold/alert/latency
- `src/record_data.py`: CLI tool for recording wav samples
- `src/train.py`: autoencoder training pipeline
- `src/train_predictor.py`: predictor training pipeline
- `src/replay_recording_realtime.py`: offline wav replay through autoencoder pipeline
- `src/replay_recording_realtime_predictor.py`: offline wav replay through predictor pipeline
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

## Output Logs

- `pipeline.py` logs to `logs.db`
- `pipeline_predictor.py` logs to `logs_predictor.db`
- Replay scripts log to separate replay-specific db files

Each log row stores:
- timestamp
- anomaly score
- current adaptive threshold
- alert flag
- processing latency (ms)
