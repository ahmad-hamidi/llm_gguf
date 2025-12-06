package com.example.llamandroid

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

class LocalLlmManager(private val context: Context) {

    private var initialized = false

    suspend fun initIfNeeded() = withContext(Dispatchers.IO) {
        if (initialized) return@withContext

        val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
        val modelFile = File(modelsDir, "tinyllama.gguf")

        copyModelFromAssetsIfNeeded(
            assetName = "models/tinyllama.gguf",
            outFile = modelFile
        )

        println("outFile X1")
        val ok = LlamaNative.initModel(
            modelPath = modelFile.absolutePath,
            nCtx = 2048,
            nThreads = Runtime.getRuntime().availableProcessors() / 2
        )
        println("outFile X2")
        initialized = ok
    }

    suspend fun generate(prompt: String): String = withContext(Dispatchers.IO) {
        if (!initialized) {
            throw IllegalStateException("Model not initialized")
        }
        LlamaNative.predict(prompt)
    }

    fun release() {
        if (initialized) {
            LlamaNative.release()
            initialized = false
        }
    }

    private fun copyModelFromAssetsIfNeeded(assetName: String, outFile: File) {
        if (outFile.exists()) {
            println("outFile exists")
            return
        }
        println("outFile not exists")
        outFile.outputStream().use { output ->
            context.assets.open(assetName).use { input ->
                val buffer = ByteArray(8 * 1024)
                while (true) {
                    val read = input.read(buffer)
                    if (read <= 0) break
                    output.write(buffer, 0, read)
                }
            }
        }
    }
}
