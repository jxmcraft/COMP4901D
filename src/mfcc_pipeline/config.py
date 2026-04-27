"""Hyperparameters and paths for the anomaly monitor pipeline."""

# Audio
SAMPLE_RATE = 16000
WINDOW_SEC = 2
STEP_SEC = 1
CHUNK = 1024

# Features
N_MFCC = 13
SPECTRAL_FEATURES: tuple[str, ...] = ("centroid", "rolloff", "zcr")

# models
AE_INPUT_DIM = 16
AE_HIDDEN_DIMS: tuple[int, ...] = (32, 16, 32)
PEM_INPUT_DIM = 16
PEM_HIDDEN_DIM = 32
PEM_NUM_LAYERS = 2
PEM_HISTORY = 10

# Drift detection
KS_WINDOW_SIZE = 100
KS_P_THRESH = 0.05
PERF_MON_WINDOW = 50
FPR_THRESH = 0.05

# Adaptation
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 1e-4
NORMAL_BUFFER_SIZE = 500

# Thresholding
THRESH_WINDOW = 100
THRESH_SIGMA = 3.0

# Logging
DB_PATH = "mfcc_pipeline.db"

# Default folder for training WAVs (dashboard + docs); create under project root.
TRAINING_DATA_DIR = "audio/training_audio"

# Training / streaming (needs WAV length >= (TRAIN_WINDOWS - 1) * STEP_SEC + WINDOW_SEC)
TRAIN_WINDOWS = 48
# SQLite metrics rows (dashboard): frequent. Console summary: less spam.
METRICS_DB_INTERVAL_SEC = 1.0
METRICS_PRINT_INTERVAL_SEC = 10.0
BURN_IN_WINDOWS = 20
