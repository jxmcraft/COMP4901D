# Training audio

Put **mono, 16 kHz, 16-bit PCM WAV** files here for the web UI and for CLI training.

- **Browser recording** (dashboard): saved under `recordings/` as `browser_<timestamp>.wav`.
- **Optional upload** in the dashboard: `uploads/`.
- Drop other files anywhere under `data/training/`.
- Minimum useful length is about **49 seconds** for default `TRAIN_WINDOWS` (see `anomaly_monitor/config.py`).
