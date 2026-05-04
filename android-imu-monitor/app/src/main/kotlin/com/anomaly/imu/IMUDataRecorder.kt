package com.anomaly.imu

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.*

/**
 * Records raw IMU data to CSV format for training on desktop.
 * Saves to device external storage (accessible via adb pull).
 */
class IMUDataRecorder(
    private val context: Context,
    private val activityName: String,  // "still", "walking", "scrolling"
) {
    private val recordDir = File(context.getExternalFilesDir(null), "imu_recordings")
    private val dateFormat = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)
    private val sessionId = System.currentTimeMillis()

    private lateinit var csvFile: File
    private var isRecording = false
    private var sampleCount = 0

    init {
        recordDir.mkdirs()
    }

    fun startRecording(): String {
        // Create filename: still_session_1714743600000.csv
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        csvFile = File(recordDir, "${activityName}_session_${timestamp}.csv")

        // Write header
        csvFile.writeText(
            "timestamp_ms,timestamp_iso,ax,ay,az,gx,gy,gz,activity,session_id\n"
        )

        isRecording = true
        sampleCount = 0

        return csvFile.absolutePath
    }

    fun stopRecording(): Int {
        isRecording = false
        return sampleCount
    }

    fun recordSample(
        accelX: Float,
        accelY: Float,
        accelZ: Float,
        gyroX: Float,
        gyroY: Float,
        gyroZ: Float,
        timestamp: Long = System.currentTimeMillis(),
    ) {
        if (!isRecording) return

        val timeStr = dateFormat.format(Date(timestamp))
        val line = "$timestamp,$timeStr,$accelX,$accelY,$accelZ,$gyroX,$gyroY,$gyroZ,$activityName,$sessionId\n"

        try {
            csvFile.appendText(line)
            sampleCount++
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    fun isRecording(): Boolean = isRecording

    fun getSampleCount(): Int = sampleCount

    fun getFilePath(): String = if (::csvFile.isInitialized) csvFile.absolutePath else ""

    companion object {
        fun getRecordingsDir(context: Context): File {
            return File(context.getExternalFilesDir(null), "imu_recordings")
        }

        fun listRecordings(context: Context): List<File> {
            val dir = getRecordingsDir(context)
            return dir.listFiles()?.toList() ?: emptyList()
        }

        fun getDirectoryPath(context: Context): String {
            return getRecordingsDir(context).absolutePath
        }
    }
}

