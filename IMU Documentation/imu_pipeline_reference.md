# IMU Pipeline Reference

Real-time IMU anomaly detection using a **Prediction Error Model (PEM)** with **adaptive z-score thresholding** and **on-device learning**.

## Overview

The IMU pipeline detects anomalies in 6-axis inertial measurement unit (IMU) data (accelerometer + gyroscope) using an unsupervised neural network approach:

1. **Feature Extraction**: Convert raw IMU windows → fixed-dimensional feature vectors (30-dim)
2. **Prediction Model**: Train a GRU to predict next-frame features
3. **Anomaly Scoring**: MSE between predicted and actual features
4. **Adaptive Threshold**: Track rolling mean/std of scores; trigger alerts when score > mean + σ × std
5. **Online Updates** (optional): Retrain PEM on device using buffered "normal" samples

### Architecture
# IMU Pipeline Reference (moved)

This file has been consolidated. The canonical, up-to-date IMU documentation lives in:

`COMP4901D/IMU_docs/README.md`

Please read the consolidated documentation for the full pipeline reference, recording guide, training steps, and deployment instructions.

```python
from imu_pipeline.feature_extractor import FeatureExtractor
from imu_pipeline.inference_engine import InferenceEngine
from imu_pipeline.adaptive_threshold import AdaptiveThreshold
from imu_pipeline.models import PredictionModel, load_model

# Load model
pem = PredictionModel()
load_model(pem, "saved_models/imu/pem.pt", device="cpu")

# Initialize components
extractor = FeatureExtractor()
engine = InferenceEngine(pem, device="cpu")
threshold = AdaptiveThreshold(sigma=2.5)

# Stream processing
for imu_window in stream:  # shape: (200, 6)
    # Extract & normalize features
    feat_raw = extractor.extract(imu_window)  # (30,)
    feat_norm = extractor.normalise(feat_raw)  # (30,)
    
    # Compute anomaly score
    score = engine.compute_score(feat_norm)
    
    # Update threshold & check
    threshold.update(score)
    is_anomaly = threshold.is_anomaly(score)
    
    if is_anomaly:
        print(f"ANOMALY: score={score:.4f}, threshold={threshold.get_threshold():.4f}")
```

## Online Updates

Optionally retrain PEM on buffered normal samples to adapt to environment changes.

### Configuration

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `ONLINE_UPDATE_ENABLED` | True | Enable retraining |
| `ONLINE_UPDATE_BUFFER_SIZE` | 128 | Max buffered samples |
| `ONLINE_UPDATE_MIN_BUFFER_SIZE` | 16 | Min samples before retraining |
| `ONLINE_UPDATE_EVERY_WINDOWS` | 600 | Retrain every N frames (~10 min) |
| `ONLINE_UPDATE_PEM_EPOCHS` | 1 | Epochs per retrain |
| `ONLINE_UPDATE_SAFE_SIGMA` | 2.0 | Only buffer "safe" samples |

### Usage

```python
from imu_pipeline.online_updates import OnlineUpdateManager

manager = OnlineUpdateManager(pem, device="cpu")

for imu_window in stream:
    feat_norm = extractor.extract_and_normalise(imu_window)
    score = engine.compute_score(feat_norm)
    
    # Observe score; manager decides when to retrain
    safe = score < threshold.get_threshold()
    updated = manager.observe(feat_norm, score, safe_sample=safe)
    
    if updated:
        print("Model retrained on device!")
```

## Testing

```bash
# Run unit tests
pytest tests/test_imu_feature_extractor.py -v
pytest tests/test_imu_inference.py -v

# Full pipeline test
PYTHONPATH=src python -c "
from imu_pipeline.feature_extractor import FeatureExtractor
import numpy as np
ex = FeatureExtractor()
window = np.random.randn(200, 6).astype(np.float32)
feat = ex.extract(window)
print(f'Feature shape: {feat.shape}')
"
```

## Android Integration

### Exported Artifacts for Mobile

After training, the following files are ready for Android:

```
saved_models/imu/
├── pem_scripted.pt      # TorchScript model
├── norm_stats.json      # Normalization parameters
└── config.json          # Configuration metadata
```

### Kotlin Integration

Copy these files to `android-imu-monitor/app/src/main/assets/models/` and load via PyTorch Mobile:

```kotlin
val module = Module.load("models/pem_scripted.pt")
val tensor = Tensor.fromBlob(input, longArrayOf(1, 10, 30))
val output = module.forward(IValue.from(tensor)).toTensor()
```

See [android-imu-monitor/README.md](../android-imu-monitor/README.md) for full Kotlin implementation.

## Performance Metrics

### Typical Latency (Desktop CPU)
- Feature extraction: ~1 ms
- PEM inference: ~5 ms
- Total per window: ~10 ms (enough for 1 sec windows at 100 Hz sampling)

### Model Size
- TorchScript PEM: ~200 KB (fits easily on mobile)
- Normalization JSON: ~2 KB

### Memory Usage
- Inference engine history: ~12 KB (10 frames × 30 dims × 4 bytes)
- Model weights: ~200 KB
- Total: <1 MB on-device

## Troubleshooting

### Issue: Poor anomaly detection
- **Cause**: Threshold sigma too high or model underfitted
- **Solution**: 
  - Reduce `THRESHOLD_SIGMA` (try 2.0 instead of 2.5)
  - Train longer with more diverse data
  - Check feature normalization stats

### Issue: Too many false alarms
- **Cause**: Threshold sigma too low or normal data distribution changes
- **Solution**:
  - Increase `THRESHOLD_SIGMA` (try 3.0)
  - Enable online updates to adapt model
  - Ensure training data covers expected normal range

### Issue: Model not improving during online updates
- **Cause**: Buffering "false normal" samples
- **Solution**:
  - Increase `ONLINE_UPDATE_SAFE_SIGMA` to be more selective
  - Reduce `ONLINE_UPDATE_EPOCHS` to avoid overfitting

## References

- **PEM Architecture**: GRU → Linear head (similar to MFCC pipeline)
- **Thresholding**: Z-score based on rolling window statistics
- **Feature Engineering**: Time-domain statistics (mean, std, RMS, peak, kurtosis)
- **Mobile Deployment**: PyTorch Mobile + TorchScript

## Next Steps

1. [Generate training data](../scripts/generate_synthetic_imu.py)
2. [Train PEM](../scripts/imu_train.py)
3. [Export to mobile](../scripts/imu_export_model.py)
4. [Build Android app](../android-imu-monitor/README.md)
5. [Deploy on device](../android-imu-monitor/README.md)

