package com.anomaly.imu

import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import kotlin.math.sqrt

/**
 * PEM inference engine using PyTorch Mobile.
 * Maintains history buffer for GRU and computes prediction error.
 */
class PEMInferenceEngine(
    private val modelPath: String,
    private val featureDim: Int = 30,
    private val historyLen: Int = 10,
) {
    private lateinit var module: Module
    private val history = mutableListOf<FloatArray>()
    private var isInitialized = false
    private var initError: Exception? = null

    fun initialize(): Boolean {
        return try {
            module = Module.load(modelPath)
            isInitialized = true
            true
        } catch (e: Exception) {
            initError = e
            false
        }
    }

    fun getInitError(): Exception? = initError

    fun computeScore(features: FloatArray): Float {
        if (!isInitialized) return 0f
        if (features.size != featureDim) return 0f

        history.add(features)

        // Warmup phase: return L2 norm
        if (history.size < historyLen) {
            val norm = sqrt(features.map { it * it }.sum())
            return norm
        }

        // Keep only last historyLen frames
        if (history.size > historyLen) {
            history.removeAt(0)
        }

        return try {
            // Stack history into tensor (1, historyLen, featureDim)
            val historyArray = history.map { it.toList() }.flatten().toFloatArray()
            val seq = Tensor.fromBlob(
                historyArray,
                longArrayOf(1L, historyLen.toLong(), featureDim.toLong())
            )

            // Run inference
            val output = module.forward(IValue.from(seq)).toTensor()
            val outputData = output.dataAsFloatArray

            // Compute MSE: mean((output - features)^2)
            var mse = 0f
            for (i in features.indices) {
                val diff = outputData[i] - features[i]
                mse += diff * diff
            }
            mse / features.size

        } catch (e: Exception) {
            0f
        }
    }

    fun resetHistory() {
        history.clear()
    }
}

