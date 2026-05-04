package com.anomaly.imu

import kotlin.math.sqrt

/**
 * Adaptive z-score thresholding for anomaly detection.
 * Maintains rolling window of scores and dynamically computes threshold.
 */
class AdaptiveThreshold(
    private val windowSize: Int = 100,
    private val sigma: Float = 2.5f,
    private val warmupSamples: Int = 20,
) {
    private val window = mutableListOf<Float>()
    private var samplesSeen = 0

    fun reset() {
        window.clear()
        samplesSeen = 0
    }

    fun update(score: Float) {
        window.add(score)
        samplesSeen++

        // Keep only last windowSize samples
        if (window.size > windowSize) {
            window.removeAt(0)
        }
    }

    fun getThreshold(): Float {
        if (samplesSeen < warmupSamples || window.size < 2) {
            return Float.MAX_VALUE
        }

        val mean = window.average().toFloat()
        val variance = window.map { (it - mean) * (it - mean) }.average()
        val std = sqrt(variance).toFloat()

        return mean + sigma * std
    }

    fun isAnomaly(score: Float): Boolean {
        return score > getThreshold()
    }

    fun getStats(): Pair<Float, Float>? {
        if (window.size < 2) return null
        val mean = window.average().toFloat()
        val variance = window.map { (it - mean) * (it - mean) }.average()
        val std = sqrt(variance).toFloat()
        return Pair(mean, std)
    }
}

