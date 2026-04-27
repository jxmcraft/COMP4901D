# Audio Files

This directory contains training and testing audio files for the anomaly detection pipelines.

## Folders

- **training_audio/** — Audio files used to train the models on normal behavior
- **testing_audio/** — Audio files used to test and validate the models (can include anomalies)

## File Format

- **Format:** WAV (PCM)
- **Sample Rate:** 16 kHz (mono)
- **Bit Depth:** 16-bit

## Usage

### Training Audio
Place normal audio samples here. These are used to train the autoencoder and prediction-error models to learn what "normal" looks like.

```bash
cd audio-anomaly-detection
python src/train.py  # Uses audio files referenced in config
```

### Testing Audio
Place audio files (normal or anomalous) here for validation and experimentation:

```bash
cd audio-anomaly-detection
python src/replay_recording_realtime.py --file ../audio/testing_audio/sample.wav --duration 30 --no-realtime
```
