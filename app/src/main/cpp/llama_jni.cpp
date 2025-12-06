#include <jni.h>
#include <string>
#include <vector>
#include <android/log.h>

#include "llama.h"

#define LOG_TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// Global state (satu model/shared)
static llama_model   *g_model   = nullptr;
static llama_context *g_ctx     = nullptr;
static const llama_vocab *g_vocab = nullptr;
static llama_sampler *g_smpl    = nullptr;

// Bersihin semua resource llama
static void llama_jni_free_all() {
    if (g_smpl) {
        llama_sampler_free(g_smpl);
        g_smpl = nullptr;
    }
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_vocab = nullptr;
}

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_example_llamandroid_LlamaNative_initModel(
        JNIEnv *env,
        jobject /* this */,
        jstring jModelPath,
        jint nCtx,
        jint nThreads
) {
    const char *modelPath = env->GetStringUTFChars(jModelPath, nullptr);
    LOGI("Init model: %s (ctx=%d, threads=%d)", modelPath, nCtx, nThreads);

    // Bersihin kalau sebelumnya sudah ada
    llama_jni_free_all();

    // ⚠️ TIDAK ADA ggml_backend_load_all() di sini (menghindari crash Android)

    // --- Load model ---
    llama_model_params model_params = llama_model_default_params();
    // Kalau mau GPU, set di sini:
    // model_params.n_gpu_layers = 0; // CPU only

    g_model = llama_model_load_from_file(modelPath, model_params);
    if (g_model == nullptr) {
        LOGE("Failed to load model from %s", modelPath);
        env->ReleaseStringUTFChars(jModelPath, modelPath);
        llama_jni_free_all();
        return JNI_FALSE;
    }

    g_vocab = llama_model_get_vocab(g_model);
    if (!g_vocab) {
        LOGE("Failed to get vocab from model");
        env->ReleaseStringUTFChars(jModelPath, modelPath);
        llama_jni_free_all();
        return JNI_FALSE;
    }

    // --- Create context ---
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx     = nCtx;
    ctx_params.n_batch   = 256;
    ctx_params.n_threads = nThreads;
    ctx_params.no_perf   = true;  // matikan perf logging

    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (g_ctx == nullptr) {
        LOGE("Failed to create llama_context");
        env->ReleaseStringUTFChars(jModelPath, modelPath);
        llama_jni_free_all();
        return JNI_FALSE;
    }

    // --- Sampler: chain + greedy ---
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    g_smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(g_smpl, llama_sampler_init_greedy());

    env->ReleaseStringUTFChars(jModelPath, modelPath);
    LOGI("Model init OK");
    return JNI_TRUE;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_example_llamandroid_LlamaNative_predict(
        JNIEnv *env,
        jobject /* this */,
        jstring jPrompt,
        jint maxTokens,
        jfloat /*temperature*/,
        jfloat /*topP*/
) {
    if (!g_model || !g_ctx || !g_vocab || !g_smpl) {
        LOGE("Model not initialized");
        return env->NewStringUTF("[error] model not initialized");
    }

    const char *prompt_cstr = env->GetStringUTFChars(jPrompt, nullptr);
    std::string prompt(prompt_cstr);
    env->ReleaseStringUTFChars(jPrompt, prompt_cstr);

    LOGI("Predict called. Prompt len = %zu, maxTokens = %d",
            prompt.size(), maxTokens);

    if (prompt.empty()) {
        return env->NewStringUTF("");
    }

    // --------- Tokenize prompt (API baru) ---------

    // 1) Cari panjang token yang dibutuhkan
    int n_prompt = -llama_tokenize(
            g_vocab,
            prompt.c_str(),
            (int)prompt.size(),
            nullptr,
            0,
            true,   // add_bos
            true    // parse_special
    );

    if (n_prompt <= 0) {
        LOGE("Failed to tokenize prompt, n_prompt = %d", n_prompt);
        return env->NewStringUTF("[error] tokenize failed");
    }

    std::vector<llama_token> prompt_tokens(n_prompt);

    // 2) Tokenisasi sebenarnya
    int n_tok_res = llama_tokenize(
            g_vocab,
            prompt.c_str(),
            (int)prompt.size(),
            prompt_tokens.data(),
            (int)prompt_tokens.size(),
            true,
            true
    );

    if (n_tok_res < 0) {
        LOGE("Tokenize failed (2nd pass), code = %d", n_tok_res);
        return env->NewStringUTF("[error] tokenize failed");
    }

    // ------ Siapkan batch awal (prompt) ------
    llama_batch batch = llama_batch_get_one(
            prompt_tokens.data(),
            (int)prompt_tokens.size()
    );

    if (llama_model_has_encoder(g_model)) {
        // Untuk encoder-decoder (jarang di LLaMA normal)
        if (llama_encode(g_ctx, batch) != 0) {
            LOGE("llama_encode failed");
            return env->NewStringUTF("[error] encode failed");
        }

        llama_token decoder_start = llama_model_decoder_start_token(g_model);
        if (decoder_start == LLAMA_TOKEN_NULL) {
            decoder_start = llama_vocab_bos(g_vocab);
        }

        batch = llama_batch_get_one(&decoder_start, 1);
    }

    std::string result;
    int n_predict = maxTokens;
    int n_decode  = 0;
    llama_token new_token_id;

    // ------ Main decode loop ------
    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {

        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed");
            break;
        }

        n_pos += batch.n_tokens;

        // Sample token dari sampler chain
        new_token_id = llama_sampler_sample(g_smpl, g_ctx, -1);

        // EOG?
        if (llama_vocab_is_eog(g_vocab, new_token_id)) {
            LOGI("EOG token detected, stopping generation");
            break;
        }

        // Convert token → string
        char buf[256];
        int n = llama_token_to_piece(
                g_vocab,
                new_token_id,
                buf,
                (int)sizeof(buf),
                0,
                true
        );

        if (n < 0) {
            LOGE("llama_token_to_piece failed");
            break;
        }

        result.append(buf, n);
        n_decode++;

        // Siapkan batch berikutnya (token yang baru di-sample)
        batch = llama_batch_get_one(&new_token_id, 1);
    }

    LOGI("Decoded %d tokens", n_decode);

    return env->NewStringUTF(result.c_str());
}

extern "C"
JNIEXPORT void JNICALL
Java_com_example_llamandroid_LlamaNative_release(
        JNIEnv * /*env*/,
jobject /*this*/
) {
LOGI("Releasing llama resources");
llama_jni_free_all();
}
