package com.anomaly.imu

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import android.util.Log

/**
 * Main activity: orchestrates IMU collection, feature extraction, inference, and alerts.
 * Also handles data recording for training.
 */
class MainActivity : AppCompatActivity() {
    private val tag = "IMU_Anomaly"
    private val requestCodeSensorPermission = 100

    // Components
    private lateinit var sensorCollector: IMUSensorCollector
    private lateinit var featureExtractor: FeatureExtractor
    private lateinit var pemEngine: PEMInferenceEngine
    private lateinit var threshold: AdaptiveThreshold
    private lateinit var alertManager: AlertManager

    // Recording
    private var stillRecorder: IMUDataRecorder? = null
    private var walkingRecorder: IMUDataRecorder? = null
    private var scrollingRecorder: IMUDataRecorder? = null
    private var currentRecorder: IMUDataRecorder? = null

    // UI
    private lateinit var statusText: TextView
    private lateinit var scoreText: TextView
    private lateinit var thresholdText: TextView
    private lateinit var recordingStatusText: TextView
    private lateinit var stillButton: Button
    private lateinit var walkingButton: Button
    private lateinit var scrollingButton: Button
    private lateinit var recordingContainerLayout: LinearLayout

    // State
    private var isRunning = false
    private var windowCount = 0
    private var isRecordingMode = false
    private val handler = Handler(Looper.getMainLooper())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Load config from assets
        val config = ConfigLoader.loadConfig(this)
        val normStats = ConfigLoader.loadNormalizationStats(this)

        Log.d(tag, "Config loaded: featureDim=${config.featureDim}, historyLen=${config.historyLen}")

        // Initialize components
        featureExtractor = FeatureExtractor(
            featureDim = config.featureDim,
            sampleRateHz = config.sampleRateHz,
        )
        featureExtractor.setNormalizationParams(
            normStats.mean.toFloatArray(),
            normStats.std.toFloatArray(),
        )

        pemEngine = PEMInferenceEngine(
            modelPath = "models/pem_scripted.pt",
            featureDim = config.featureDim,
            historyLen = config.historyLen,
        )

        threshold = AdaptiveThreshold(
            windowSize = 100,
            sigma = config.thresholdSigma,
            warmupSamples = 20,
        )

        alertManager = AlertManager(this)
        sensorCollector = IMUSensorCollector(this)

        // UI
        statusText = findViewById(R.id.statusText)
        scoreText = findViewById(R.id.scoreText)
        thresholdText = findViewById(R.id.thresholdText)
        recordingStatusText = findViewById(R.id.recordingStatusText)
        stillButton = findViewById(R.id.stillButton)
        walkingButton = findViewById(R.id.walkingButton)
        scrollingButton = findViewById(R.id.scrollingButton)
        recordingContainerLayout = findViewById(R.id.recordingContainerLayout)

        // Recording button listeners
        stillButton.setOnClickListener { toggleRecording("still") }
        walkingButton.setOnClickListener { toggleRecording("walking") }
        scrollingButton.setOnClickListener { toggleRecording("scrolling") }

        updateStatus("Initializing...")

        // Request permissions and start
        if (requestSensorPermission()) {
            startMonitoring()
        }
    }

    private fun requestSensorPermission(): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            if (ContextCompat.checkSelfPermission(
                    this,
                    Manifest.permission.BODY_SENSORS
                ) != PackageManager.PERMISSION_GRANTED
            ) {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.BODY_SENSORS),
                    requestCodeSensorPermission
                )
                return false
            }
        }
        return true
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)

        if (requestCode == requestCodeSensorPermission) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startMonitoring()
            } else {
                updateStatus("❌ Sensor permission denied")
            }
        }
    }

    private fun toggleRecording(activity: String) {
        if (currentRecorder?.isRecording() == true) {
            // Stop current recording
            val samplCount = currentRecorder?.stopRecording() ?: 0
            val filePath = currentRecorder?.getFilePath() ?: ""
            updateRecordingStatus("✓ Saved: $samplCount samples to\n$filePath")
            Log.i(tag, "Recording stopped: $activity, samples=$samplCount, file=$filePath")
            currentRecorder = null
        } else {
            // Start new recording
            val recorder = IMUDataRecorder(this, activity)
            val filePath = recorder.startRecording()
            currentRecorder = recorder
            updateRecordingStatus("🔴 Recording: $activity\nFile: $filePath")
            Log.i(tag, "Recording started: $activity at $filePath")
        }
    }

    private fun updateRecordingStatus(message: String) {
        handler.post {
            recordingStatusText.text = message
        }
    }
        // Initialize PEM model
        if (!pemEngine.initialize()) {
            updateStatus("❌ Failed to load PEM model: ${pemEngine.getInitError()?.message}")
            return
        }

        updateStatus("✓ Model loaded. Starting sensors...")
        isRunning = true

        sensorCollector.startListening { imuWindow ->
            processWindow(imuWindow)
        }
    }

    private fun processWindow(imuWindow: FloatArray) {
        val startTime = System.nanoTime()

        // Record raw IMU data if recording
        if (currentRecorder?.isRecording() == true) {
            // imuWindow is (200, 6) flattened = 1200 floats
            // Extract each sample and record it
            val n_samples = imuWindow.size / 6
            for (i in 0 until n_samples) {
                val ax = imuWindow[i * 6]
                val ay = imuWindow[i * 6 + 1]
                val az = imuWindow[i * 6 + 2]
                val gx = imuWindow[i * 6 + 3]
                val gy = imuWindow[i * 6 + 4]
                val gz = imuWindow[i * 6 + 5]
                val timestamp = System.currentTimeMillis() - (200 - i) * 10L  // Estimate timestamp
                currentRecorder?.recordSample(ax, ay, az, gx, gy, gz, timestamp)
            }

            // Update UI with recording progress
            handler.post {
                recordingStatusText.text =
                    "🔴 Recording: ${currentRecorder?.activityName}\nSamples: ${currentRecorder?.getSampleCount()}"
            }
            return  // Don't run inference while recording
        }

        try {
            // Extract features
            val featRaw = featureExtractor.extract(imuWindow)
            val featNorm = featureExtractor.normalise(featRaw)

            // Compute PEM score
            val score = pemEngine.computeScore(featNorm)

            // Update threshold and check anomaly
            threshold.update(score)
            val thresholdVal = threshold.getThreshold()
            val isAnomaly = threshold.isAnomaly(score)

            // Update UI
            val inferenceTimeMs =
                (System.nanoTime() - startTime) / 1_000_000f  // Convert to ms

            handler.post {
                windowCount++
                scoreText.text = "Score: %.4f".format(score)
                thresholdText.text = "Threshold: %.4f".format(thresholdVal)
                statusText.text =
                    if (isAnomaly) "🚨 ANOMALY DETECTED!" else "✓ Normal (${windowCount} windows)"
            }

            // Log metrics
            alertManager.logMetrics(score, thresholdVal, isAnomaly, inferenceTimeMs)

            // Show alert if anomaly
            if (isAnomaly) {
                alertManager.showAnomalyAlert(score, thresholdVal)
                Log.w(tag, "ANOMALY: score=$score, threshold=$thresholdVal")
            }

            Log.d(
                tag,
                "Window $windowCount: score=$score, threshold=$thresholdVal, anomaly=$isAnomaly, inference=${inferenceTimeMs}ms"
            )

        } catch (e: Exception) {
            Log.e(tag, "Error processing window", e)
            updateStatus("❌ Error: ${e.message}")
        }
    }

    private fun updateStatus(message: String) {
        handler.post {
            statusText.text = message
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        sensorCollector.stopListening()
        isRunning = false
    }
}

