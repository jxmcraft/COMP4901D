package com.anomaly.imu

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.os.Build
import androidx.core.app.NotificationCompat
import java.io.File
import java.text.SimpleDateFormat
import java.util.*

/**
 * Alert manager for anomalies.
 * Shows notifications and logs to device storage.
 */
class AlertManager(private val context: Context) {
    private val notificationManager =
        context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
    private val logDir = File(context.getExternalFilesDir(null), "logs")
    private val dateFormat = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS", Locale.US)

    init {
        logDir.mkdirs()
        createNotificationChannel()
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "Anomaly Alerts",
                NotificationManager.IMPORTANCE_HIGH
            ).apply {
                description = "Notifications for detected anomalies"
                enableVibration(true)
            }
            notificationManager.createNotificationChannel(channel)
        }
    }

    fun showAnomalyAlert(
        score: Float,
        threshold: Float,
        timestamp: Long = System.currentTimeMillis(),
    ) {
        val notification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle("Anomaly Detected!")
            .setContentText("Score: %.4f > Threshold: %.4f".format(score, threshold))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)
            .build()

        notificationManager.notify(NOTIFICATION_ID, notification)
        logAnomaly(score, threshold, timestamp)
    }

    fun logAnomaly(
        score: Float,
        threshold: Float,
        timestamp: Long = System.currentTimeMillis(),
    ) {
        try {
            val logFile = File(logDir, "anomalies.csv")
            val isNewFile = !logFile.exists()

            logFile.appendText(
                if (isNewFile) {
                    "timestamp,score,threshold,unix_ms\n"
                } else {
                    ""
                }
            )

            val timeStr = dateFormat.format(Date(timestamp))
            logFile.appendText("$timeStr,$score,$threshold,$timestamp\n")

        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    fun logMetrics(
        score: Float,
        threshold: Float,
        isAnomaly: Boolean,
        inferenceTimeMs: Float,
        timestamp: Long = System.currentTimeMillis(),
    ) {
        try {
            val logFile = File(logDir, "metrics.csv")
            val isNewFile = !logFile.exists()

            logFile.appendText(
                if (isNewFile) {
                    "timestamp,score,threshold,is_anomaly,inference_ms,unix_ms\n"
                } else {
                    ""
                }
            )

            val timeStr = dateFormat.format(Date(timestamp))
            logFile.appendText(
                "$timeStr,$score,$threshold,$isAnomaly,$inferenceTimeMs,$timestamp\n"
            )

        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    companion object {
        private const val CHANNEL_ID = "anomaly_alerts"
        private const val NOTIFICATION_ID = 1
    }
}

