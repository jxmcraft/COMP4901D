package com.anomaly.imu

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import androidx.core.util.CircularIntArray
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.cos

/**
 * Collects IMU data from accelerometer and gyroscope sensors.
 * Buffers 2-second windows (200 samples at 100 Hz) and emits every 1 second.
 */
class IMUSensorCollector(context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyroscope = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

    private val windowSizeSamples = 200  // 2 sec @ 100 Hz
    private val stepSizeSamples = 100    // 1 sec @ 100 Hz
    private val buffer = mutableListOf<FloatArray>()  // Each entry: [ax, ay, az, gx, gy, gz]

    private var accelX = 0f
    private var accelY = 0f
    private var accelZ = 0f
    private var gyroX = 0f
    private var gyroY = 0f
    private var gyroZ = 0f

    private var onNewWindow: ((FloatArray) -> Unit)? = null
    private var isListening = false

    fun startListening(callback: (FloatArray) -> Unit) {
        this.onNewWindow = callback
        isListening = true

        accelerometer?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }
        gyroscope?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }
    }

    fun stopListening() {
        isListening = false
        sensorManager.unregisterListener(this)
        buffer.clear()
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                accelX = event.values[0]
                accelY = event.values[1]
                accelZ = event.values[2]
            }
            Sensor.TYPE_GYROSCOPE -> {
                gyroX = event.values[0]
                gyroY = event.values[1]
                gyroZ = event.values[2]
            }
        }

        // Add combined sample to buffer
        buffer.add(floatArrayOf(accelX, accelY, accelZ, gyroX, gyroY, gyroZ))

        // Emit window every 100 samples (1 sec at 100 Hz)
        if (buffer.size >= stepSizeSamples) {
            // Extract last windowSizeSamples
            val start = maxOf(0, buffer.size - windowSizeSamples)
            val window = buffer.subList(start, buffer.size).flatMap { it.toList() }.toFloatArray()
            onNewWindow?.invoke(window)

            // Remove oldest sample to maintain sliding window
            if (buffer.size > stepSizeSamples) {
                buffer.removeAt(0)
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}

