
# IMU Data Recording & Training Guide (moved)

This detailed recording and training guide has been consolidated. The canonical guide now lives in:

`COMP4901D/IMU_docs/README.md`

Please open that file for the full, up-to-date instructions on recording IMU data, transferring CSVs, merging, training, and deployment.


### Option B: Keep sessions separate (for analysis)
Each session remains its own CSV:
- `still_session_*.csv`
- `walking_session_*.csv`
- `scrolling_session_*.csv`

You can train on all of them merged, or select subsets.

---

## Step 4: Train PEM Model on Real Data

### Quick training (test)
```bash
cd COMP4901D

# Train for 5 epochs (quick test, ~1 min on GPU)
PYTHONPATH=src python scripts/imu_train.py \
    --input audio/imu_training/all_normal_merged.csv \
    --output saved_models/imu_real/ \
    --epochs 5 \
    --device cuda  # Use 'cpu' if no GPU
```

### Full training (production)
```bash
# Train for 30 epochs (5-10 min on GPU)
PYTHONPATH=src python scripts/imu_train.py \
    --input audio/imu_training/all_normal_merged.csv \
    --output saved_models/imu_real/ \
    --epochs 30 \
    --device cuda
```

### Expected output
```
Loading IMU data from audio/imu_training/all_normal_merged.csv...
  Raw shape: (90000, 6)
  Windows shape: (4496, 200, 6)

Extracting features...
  Raw features shape: (4496, 30)

Normalizing features...
  Normalized features shape: (4496, 30)

Training PEM for 30 epochs...
  Epoch 0/30: loss=0.1234
  Epoch 6/30: loss=0.0945
  Epoch 12/30: loss=0.0812
  Epoch 18/30: loss=0.0756
  Epoch 24/30: loss=0.0734
  Epoch 29/30: loss=0.0721

Saving PEM...
Exporting to TorchScript...
✓ Model exported to saved_models/imu_real/pem_scripted.pt
✓ Normalization stats exported to saved_models/imu_real/norm_stats.json
✓ Config metadata exported to saved_models/imu_real/config.json

✓ All artifacts exported to saved_models/imu_real
```

---

## Step 5: Deploy New Model to Phone

### Copy trained model files
```bash
# Copy the new model to Android assets
mkdir -p android-imu-monitor/app/src/main/assets/models
cp saved_models/imu_real/pem_scripted.pt android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_real/norm_stats.json android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_real/config.json android-imu-monitor/app/src/main/assets/models/
```

### Rebuild and deploy
```bash
cd android-imu-monitor

# Clean build
./gradlew clean

# Build new APK
./gradlew assembleDebug

# Install on device
./gradlew installDebug

# Verify
adb logcat | grep IMU_Anomaly
```

### Expected output
```
✓ Model loaded
✓ Config loaded: featureDim=30, historyLen=10
Window 1: score=0.0234, threshold=inf, anomaly=false
Window 2: score=0.0187, threshold=inf, anomaly=false
...
```

---

## Step 6: Test on Real Data

### Generate anomalies
Once the model is deployed on your phone with the new trained weights:

1. **Normal behavior**: Phone behaves as trained (still, walking, scrolling)
   - Scores should be low
   - Few or no anomalies

2. **Abnormal behavior**: Something different
   - Phone dropped or shaken hard
   - Phone being thrown
   - Unusual repetitive motion
   - Anomaly score spikes → Alert!

### Monitor detection
```bash
# Watch real-time detection
adb logcat | grep IMU_Anomaly

# Pull logs after testing
adb pull /sdcard/Android/data/com.anomaly.imu/files/logs/ ./test_logs
```

---

## CSV Format Reference

### Input CSV (from phone recording)
```
timestamp_ms,timestamp_iso,ax,ay,az,gx,gy,gz,activity,session_id
1714781415123,2026-05-03T14:30:15.123,0.01,-0.02,9.79,0.001,-0.003,0.002,still,1714781415000
1714781415133,2026-05-03T14:30:15.133,0.02,-0.01,9.80,0.002,-0.002,0.001,still,1714781415000
...
```

### After merging (for training)
```
timestamp_ms,ax,ay,az,gx,gy,gz
1714781415123,0.01,-0.02,9.79,0.001,-0.003,0.002
1714781415133,0.02,-0.01,9.80,0.002,-0.002,0.001
...
```

The merge script:
- Removes timestamp_iso, activity, session_id
- Keeps raw IMU data (ax, ay, az, gx, gy, gz)
- Sorts by timestamp
- Ready for training

---

## Troubleshooting

### Issue: "No CSV files found"
**Cause**: Recording didn't save files, or pulled from wrong directory  
**Solution**:
- On phone: Check recording status shows "Saved" message
- On computer: Verify file path with `ls -la imu_recordings/`
- Rerecord if needed

### Issue: "CSV has wrong columns"
**Cause**: Recording format changed  
**Solution**:
- Check that phone app is up to date
- Rerecord activity
- Contact support with sample CSV

### Issue: Model training crashes
**Cause**: Corrupted CSV or wrong format  
**Solution**:
```bash
# Check CSV validity
python -c "import pandas as pd; df = pd.read_csv('your_file.csv'); print(df.head())"

# Merge and retry
python scripts/merge_imu_recordings.py --input ./imu_recordings --output clean_data.csv
PYTHONPATH=src python scripts/imu_train.py --input clean_data.csv --epochs 5 --device cpu
```

### Issue: Training takes too long
**Cause**: CPU training is slow, or GPU not detected  
**Solution**:
```bash
# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"

# Use CPU but reduce epochs for testing
PYTHONPATH=src python scripts/imu_train.py --input data.csv --epochs 5 --device cpu

# Or use GPU
PYTHONPATH=src python scripts/imu_train.py --input data.csv --epochs 30 --device cuda
```

---

## Best Practices

### Recording
✅ Record at least 5-10 min per activity (more data = better model)  
✅ Record multiple sessions (don't just record once)  
✅ Natural behavior (don't perform artificial movements)  
✅ Use all 3 activity types (still, walking, scrolling)  

### Data
✅ Merge all sessions together for training  
✅ Check merged CSV has ~90,000+ rows  
✅ Keep backups of original recordings  

### Training
✅ Start with 30 epochs for good results  
✅ Use GPU for faster training (5-10 min vs 30 min)  
✅ Test with CPU if GPU not available (just slower)  

### Deployment
✅ Build app fresh after updating models  
✅ Clear app cache before installing new APK  
✅ Test on actual phone, not emulator  

---

## Complete Example Workflow

```bash
# Day 1: Record on phone
# (User records 3 activities, each 5-10 min)

# Day 1: Transfer to computer
adb pull /sdcard/Android/data/com.anomaly.imu/files/imu_recordings/ ./

# Day 1: Merge and train
cd COMP4901D
python scripts/merge_imu_recordings.py \
    --input ../imu_recordings \
    --output audio/imu_training/my_real_data.csv

PYTHONPATH=src python scripts/imu_train.py \
    --input audio/imu_training/my_real_data.csv \
    --output saved_models/imu_trained/ \
    --epochs 30 \
    --device cuda

# Day 1: Deploy
mkdir -p android-imu-monitor/app/src/main/assets/models
cp saved_models/imu_trained/pem_scripted.pt android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_trained/norm_stats.json android-imu-monitor/app/src/main/assets/models/
cp saved_models/imu_trained/config.json android-imu-monitor/app/src/main/assets/models/

cd android-imu-monitor
./gradlew assembleDebug
./gradlew installDebug

# Day 2: Test on phone
# (Phone now detects anomalies based on YOUR real data!)
```

---

## Next Steps

1. ✅ Build updated Android app (with recording)
2. ✅ Record 3 activities on your phone
3. ✅ Transfer CSV files to computer
4. ✅ Merge and train on real data
5. ✅ Deploy new model to phone
6. ✅ Test anomaly detection with real behavior

---

**Status**: Recording functionality ✅ ADDED  
**Ready to**: Collect real training data  
**Time to deploy**: ~1 hour (including recording time)

