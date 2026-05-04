package com.anomaly.imu

import android.content.Context
import com.google.gson.Gson
import java.io.InputStreamReader

/**
 * Configuration loader for model parameters from JSON assets.
 */
data class ModelConfig(
    val featureDim: Int = 30,
    val historyLen: Int = 10,
    val thresholdSigma: Float = 2.5f,
    val sampleRateHz: Int = 100,
    val modelType: String = "pem",
)

data class NormalizationStats(
    val mean: List<Float>,
    val std: List<Float>,
    val featureDim: Int,
)

object ConfigLoader {
    private val gson = Gson()

    fun loadConfig(context: Context, configPath: String = "models/config.json"): ModelConfig {
        return try {
            val inputStream = context.assets.open(configPath)
            val reader = InputStreamReader(inputStream)
            gson.fromJson(reader, ModelConfig::class.java)
        } catch (e: Exception) {
            ModelConfig()  // Return default
        }
    }

    fun loadNormalizationStats(
        context: Context,
        statsPath: String = "models/norm_stats.json",
    ): NormalizationStats {
        return try {
            val inputStream = context.assets.open(statsPath)
            val reader = InputStreamReader(inputStream)
            gson.fromJson(reader, NormalizationStats::class.java)
        } catch (e: Exception) {
            // Return default normalization (no normalization)
            NormalizationStats(
                mean = List(30) { 0f },
                std = List(30) { 1f },
                featureDim = 30,
            )
        }
    }
}

