"""Hyperparameters and paths for the IMU anomaly monitor pipeline."""

# Sampling & windowing
SAMPLE_RATE_HZ = 100  # Typical IMU sampling rate (100 Hz)
WINDOW_SEC = 2  # 2-second windows
STEP_SEC = 1  # 1-second stride (50% overlap)
SAMPLES_PER_WINDOW = SAMPLE_RATE_HZ * WINDOW_SEC  # 200 samples
SAMPLES_PER_STEP = SAMPLE_RATE_HZ * STEP_SEC  # 100 samples

# Feature extraction
# 6 axes: accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z
# Per-axis stats: mean, std, rms, peak, kurtosis
# Total: 6 axes * 5 stats = 30 dims
# (Alternative: 6*3 = 18 dims for mean, std, rms only)
FEATURE_STATS = ("mean", "std", "rms", "peak", "kurtosis")  # 5 stats per axis
N_AXES = 6  # accel (3) + gyro (3)
FEATURE_DIM = N_AXES * len(FEATURE_STATS)  # 30

# Models
PEM_INPUT_DIM = FEATURE_DIM  # 30
PEM_HIDDEN_DIM = 32
PEM_NUM_LAYERS = 2
PEM_HISTORY = 10  # Use last 10 feature frames for prediction

# Adaptive thresholding
THRESHOLD_WINDOW_SIZE = 100  # Rolling window for mean/std
THRESHOLD_SIGMA = 2.5  # Z-score: mean + sigma * std
THRESHOLD_WARMUP_SAMPLES = 20  # Skip first N samples for stabilization

# Online updates (on-device fine-tuning)
ONLINE_UPDATE_ENABLED = True
ONLINE_UPDATE_BUFFER_SIZE = 128  # Max samples to buffer
ONLINE_UPDATE_MIN_BUFFER_SIZE = 16  # Min samples before retrain
ONLINE_UPDATE_SCORE_WINDOW = 64
ONLINE_UPDATE_EVERY_WINDOWS = 600  # Every ~10 min at 1 frame/sec
ONLINE_UPDATE_EVERY_SECONDS = 0.0
ONLINE_UPDATE_LR = 5e-5
ONLINE_UPDATE_PEM_EPOCHS = 1
ONLINE_UPDATE_BATCH_SIZE = 16
ONLINE_UPDATE_SAFE_SIGMA = 2.0  # Only retrain on "safe" (normal) samples
ONLINE_UPDATE_WARMUP_SAMPLES = 12
ONLINE_UPDATE_BATCH_TRIGGER_SIZE = 24
ONLINE_UPDATE_ON_DRIFT = False

# Training
TRAIN_EPOCHS_PEM = 30
TRAIN_LR = 1e-3
TRAIN_BATCH_SIZE = 64
TRAIN_WINDOWS = 100  # ~100-200 sec of training data at 1 frame/sec

# Logging & metrics
DB_PATH = "imu_anomaly_monitor.db"
TRAINING_DATA_DIR = "audio/imu_training"
METRICS_DB_INTERVAL_SEC = 1.0
METRICS_PRINT_INTERVAL_SEC = 10.0
BURN_IN_WINDOWS = 20

