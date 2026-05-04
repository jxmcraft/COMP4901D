package com.anomaly.imu

import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.math.pow

/**
 * Extract 30-dimensional features from raw IMU data.
 * Per-axis (6 axes) statistics: mean, std, RMS, peak, kurtosis
 */
class FeatureExtractor(
    private val featureDim: Int = 30,
    private val sampleRateHz: Int = 100,
) {
    private var normMean: FloatArray? = null
    private var normStd: FloatArray? = null

    fun setNormalizationParams(mean: FloatArray, std: FloatArray) {
        normMean = mean
        normStd = std
    }

    fun extract(imuWindow: FloatArray): FloatArray {
        // Input: raw IMU window (200 samples * 6 axes = 1200 floats)
        // Reshape to (200, 6)
        val n_samples = imuWindow.size / 6
        if (imuWindow.size != n_samples * 6) {
            throw IllegalArgumentException("Invalid IMU window size: ${imuWindow.size}")
        }

        val features = mutableListOf<Float>()

        // Process each axis
        for (axis in 0 until 6) {
            val axisData = FloatArray(n_samples) { i ->
                imuWindow[i * 6 + axis]
            }

            // Mean
            val mean = axisData.average().toFloat()
            features.add(mean)

            // Std
            val variance = axisData.map { (it - mean).pow(2) }.average()
            val std = sqrt(variance).toFloat()
            features.add(std)

            // RMS
            val rms = sqrt(axisData.map { it.pow(2) }.average()).toFloat()
            features.add(rms)

            // Peak (max absolute value)
            val peak = axisData.map { abs(it) }.maxOrNull() ?: 0f
            features.add(peak)

            // Kurtosis (excess kurtosis)
            val kurtosis = if (std > 1e-6f) {
                val fourthMoment = axisData.map { (it - mean).pow(4) }.average()
                (fourthMoment / (std.pow(4))) - 3
            } else {
                0f
            }
            features.add(kurtosis.toFloat())
        }

        return features.toFloatArray()
    }

    fun normalise(features: FloatArray): FloatArray {
        val mean = normMean ?: return features
        val std = normStd ?: return features

        return FloatArray(features.size) { i ->
            (features[i] - mean[i]) / (std[i] + 1e-8f)
        }
    }
}

