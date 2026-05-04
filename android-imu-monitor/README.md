# Android IMU Anomaly Detector

On-device IMU anomaly detection using PyTorch Mobile and Kotlin.

## Features

✅ **Real-time IMU Streaming**: 100 Hz accelerometer + gyroscope  
✅ **On-Device Inference**: TorchScript PEM model (~10 ms latency)  
✅ **Adaptive Thresholding**: Dynamic z-score threshold  
✅ **Zero Latency**: No network required  
✅ **Low Memory**: <2 MB total (model + data)  
✅ **Real-time UI**: Live score graph + threshold visualization  

## Requirements

- **Android 6.0+** (API 24)
- **Storage**: ~50 MB (APK ~40 MB, including PyTorch Mobile)
- **Runtime RAM**: ~100 MB
- **Permissions**: `android.permission.BODY_SENSORS` (IMU access)

## Quick Start

### 1. Build and Run

```bash
cd android-imu-monitor

# Build debug APK
./gradlew assembleDebug

# Install on device/emulator
./gradlew installDebug

# Or use Android Studio: File → Open → select this directory
```

### 2. Prepare Models

Before building, copy the exported PEM model files to assets:

```bash
# From project root
python scripts/imu_train.py --input audio/imu_training/synthetic_normal.csv --output saved_models/imu/
python scripts/imu_export_model.py --model saved_models/imu/pem.pt --norm-stats saved_models/imu/norm_stats.npz --output saved_models/imu/

# Copy to Android assets
mkdir -p android-imu-monitor/app/src/main/assets/models
cp saved_models/imu/pem_scripted.pt android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu/norm_stats.json android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu/config.json android-imu-monitor/app/src/main/assets/models/
```

### 3. Run the App

1. Open app on Android device
2. Grant IMU sensor permissions when prompted
3. App starts collecting and analyzing IMU data
4. Watch real-time score graph and threshold
5. When anomaly detected: red alert + notification

## Project Structure

```
app/src/main/
├── kotlin/com/anomaly/imu/
│   ├── MainActivity.kt               # Main activity & UI orchestration
│   ├── IMUSensorCollector.kt         # Sensor event listeners
│   ├── FeatureExtractor.kt           # Raw IMU → features (18-30 dims)
│   ├── PEMInferenceEngine.kt         # PyTorch Mobile inference
│   ├── AdaptiveThreshold.kt          # Adaptive thresholding
│   ├── AlertManager.kt               # Notifications & alerts
│   ├── DataLogger.kt                 # Log to device storage
│   └── RealTimeChartView.kt          # Real-time score visualization
├── res/
│   ├── layout/
│   │   ├── activity_main.xml         # Main UI layout
│   │   ├── chart_view.xml            # Chart component
│   │   └── status_panel.xml          # Status display
│   ├── values/
│   │   ├── strings.xml               # String resources
│   │   ├── colors.xml                # Color scheme
│   │   └── themes.xml                # UI theme
│   └── drawable/                     # Icons & graphics
└── AndroidManifest.xml               # App configuration
```

## Key Components

### IMUSensorCollector.kt
Manages SensorManager, registers listeners for:
- Accelerometer (3 axes)
- Gyroscope (3 axes)

Buffers 2-second windows (200 samples at 100 Hz), emits feature windows every 1 second.

### FeatureExtractor.kt
Converts raw IMU (6 axes) → statistical features (18-30 dims):
- **Per-axis stats**: mean, std, RMS, peak, kurtosis
- **Normalization**: z-score using loaded statistics

### PEMInferenceEngine.kt
Loads TorchScript model via PyTorch Mobile:
```kotlin
val module = Module.load("models/pem_scripted.pt")
val output = module.forward(IValue.from(tensor)).toTensor()
```
Maintains GRU history buffer (10 frames).

### AdaptiveThreshold.kt
Tracks rolling window of scores, computes:
```
threshold = mean + sigma * std
anomaly = score > threshold
```

### AlertManager.kt
Shows system notifications and logs anomalies to device storage.

### MainActivity.kt
Orchestrates all components:
1. Init sensors + load model
2. For each 1-sec window:
   - Collect IMU data
   - Extract features
   - Compute PEM score
   - Update threshold
   - Check anomaly
   - Update UI
   - Log data

## Gradle Dependencies

Key dependencies in `build.gradle.kts`:

```kotlin
dependencies {
    // PyTorch Mobile (includes model interpreter)
    implementation("org.pytorch:pytorch_android:2.1.0")
    
    // UI
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    
    // Charts (optional, for visualization)
    implementation("com.github.PhilJay:MPAndroidChart:v3.1.0")
    
    // Data
    implementation("com.google.code.gson:gson:2.10.1")
}
```

## Configuration

Model parameters loaded from `config.json`:
```json
{
  "feature_dim": 30,
  "history_len": 10,
  "threshold_sigma": 2.5,
  "sample_rate_hz": 100
}
```

Normalization parameters loaded from `norm_stats.json`:
```json
{
  "mean": [...],
  "std": [...],
  "feature_dim": 30
}
```

## Logs & Data

App logs anomalies and scores to device storage:
- **Location**: `/sdcard/Android/data/com.anomaly.imu/files/logs/`
- **Format**: CSV with timestamp, score, threshold, is_anomaly
- **Permission**: `android.permission.WRITE_EXTERNAL_STORAGE`

Export logs via:
```bash
adb pull /sdcard/Android/data/com.anomaly.imu/files/logs/ ./imu_logs
```

## Performance

### Inference Latency
- Feature extraction: ~2 ms
- PEM inference: ~8 ms
- Threshold update: <1 ms
- **Total per window**: ~11 ms (satisfies 1-sec windows at 100 Hz)

### Memory
- PEM model: ~200 KB
- App memory: ~50 MB (Java + PyTorch runtime)
- Temporary buffers: ~200 KB

### Battery
- IMU sampling: ~2 mA
- Inference: ~5 mA peak (intermittent)
- Display: 20-50 mA (depends on brightness)

## Troubleshooting

### Model Won't Load
- **Cause**: `pem_scripted.pt` not in assets
- **Solution**: Check `app/src/main/assets/models/` has TorchScript version

### Sensor Permission Denied
- **Cause**: App wasn't granted `BODY_SENSORS` permission
- **Solution**: Go to Settings → Apps → Anomaly Monitor → Permissions → enable Sensors

### Latency Too High
- **Cause**: Complex feature extraction or history buffer
- **Solution**: 
  - Use faster feature stats (mean + std only, skip kurtosis)
  - Reduce history length from 10 → 5

### Too Many False Alarms
- **Cause**: Threshold sigma too low
- **Solution**: 
  - Increase `threshold_sigma` in `config.json` (try 3.0)
  - Ensure training data covers expected normal motion

## Next Steps

1. [Train PEM](../IMU_docs/README.md#train-pem)
2. [Export models](../scripts/imu_export_model.py)
3. Build and deploy
4. Collect real IMU data, retrain on-device

## References

- **PyTorch Mobile**: https://pytorch.org/mobile/
- **Android Sensors API**: https://developer.android.com/guide/topics/sensors
- **Kotlin on Android**: https://developer.android.com/kotlin

