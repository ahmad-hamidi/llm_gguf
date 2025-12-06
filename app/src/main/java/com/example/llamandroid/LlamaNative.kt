package com.example.llamandroid

object LlamaNative {

    init {
        System.loadLibrary("llama_android")
    }

    external fun initModel(
        modelPath: String,
        nCtx: Int = 2048,
        nThreads: Int = Runtime.getRuntime().availableProcessors() / 2
    ): Boolean

    external fun predict(
        prompt: String,
        maxTokens: Int = 256,
        temperature: Float = 0.7f,
        topP: Float = 0.9f
    ): String

    external fun release()
}
