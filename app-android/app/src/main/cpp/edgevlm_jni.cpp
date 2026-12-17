#include <jni.h>
#include <android/log.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <clocale>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>
#include <exception>

#include "arg.h"
#include "log.h"
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "chat.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define LOG_TAG "EdgeVlmJNI"
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN,  LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::once_flag g_backend_once;
std::mutex     g_err_mu;
std::string    g_last_error;

void set_last_error(const std::string & msg) {
    std::lock_guard<std::mutex> lk(g_err_mu);
    g_last_error = msg;
    ALOGE("%s", msg.c_str());
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lk(g_err_mu);
    return g_last_error;
}

void android_ggml_log_cb(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
    int prio = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_INFO) prio = ANDROID_LOG_INFO;
    __android_log_print(prio, LOG_TAG, "%s", text);
}

void ensure_backends_loaded() {
    std::call_once(g_backend_once, []() {
        std::setlocale(LC_NUMERIC, "C");
        ggml_time_init();
        common_init();
        llama_log_set(android_ggml_log_cb, nullptr);
        mtmd_helper_log_set(android_ggml_log_cb, nullptr);
        ggml_backend_load_all();
        ALOGI("EdgeVlmJNI initialized in main process pid=%d, devices=%zu",
              (int) getpid(), ggml_backend_dev_count());
    });
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
    return out;
}

struct EdgeVlmSession {
    common_init_result_ptr       llama_init;
    mtmd::context_ptr            ctx_vision;
    llama_model                * model   = nullptr;
    llama_context              * lctx    = nullptr;
    const llama_vocab          * vocab   = nullptr;
    common_sampler             * smpl    = nullptr;
    common_batch                 batch;
    int                          n_batch = 1024;
    int                          n_threads = 4;

    common_chat_templates_ptr    tmpls;
    std::vector<common_chat_msg> sys_history;
    std::vector<common_chat_msg> chat_history;
    bool                         use_jinja = true;
    mtmd_helper_init_opt         init_opt = mtmd_helper_init_opt_default();

    // Pre-evaluated system prompt state snapshot (KV + Qwen3.5 GDN/SSM recurrent states)
    llama_pos                    n_sys = 0;
    std::vector<uint8_t>         sys_snap;
    size_t                       sys_snap_bytes = 0;

    llama_pos                    n_past = 0;
    std::atomic<bool>            cancel_flag{false};
    std::mutex                   infer_mu;

    std::string                  backend_tag;
    double                       load_s = 0.0;

    ~EdgeVlmSession() {
        if (smpl) {
            common_sampler_free(smpl);
            smpl = nullptr;
        }
        ctx_vision.reset();
        tmpls.reset();
        llama_init.reset();
    }
};

static std::string chat_add_and_format(EdgeVlmSession & s, common_chat_msg & new_msg) {
    auto formatted = common_chat_format_single(
            s.tmpls.get(), s.chat_history, new_msg, new_msg.role == "user", s.use_jinja);
    s.chat_history.push_back(new_msg);
    return formatted;
}

static int eval_message_with_bitmaps(
        EdgeVlmSession & s,
        common_chat_msg & msg,
        mtmd::bitmaps & bitmaps,
        int64_t * out_vit_ms) {
    bool add_bos = s.chat_history.empty();
    std::string formatted_chat = chat_add_and_format(s, msg);
    if (s.cancel_flag.load()) return 0;

    const std::string marker = mtmd_default_marker();
    std::vector<std::string> segments;
    size_t start = 0;
    size_t pos;
    while ((pos = formatted_chat.find(marker, start)) != std::string::npos) {
        segments.push_back(formatted_chat.substr(start, pos - start));
        start = pos + marker.size();
    }
    segments.push_back(formatted_chat.substr(start));

    auto bitmaps_c_ptr = bitmaps.c_ptr();
    if (segments.size() - 1 != bitmaps_c_ptr.size()) {
        set_last_error("media marker count mismatch");
        return 1;
    }

    std::vector<mtmd_input_text> texts(segments.size());
    std::vector<mtmd_input_part> parts;
    for (size_t i = 0; i < segments.size(); i++) {
        texts[i] = {segments[i].data(), segments[i].size(), false, true};
        parts.push_back({&texts[i], nullptr});
        if (i < bitmaps_c_ptr.size()) {
            parts.push_back({nullptr, bitmaps_c_ptr[i]});
        }
    }
    std::vector<const mtmd_input_part *> parts_ptr;
    parts_ptr.reserve(parts.size());
    for (const auto & p : parts) parts_ptr.push_back(&p);

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    mtmd::batch_ptr mbatch;
    int32_t res = mtmd_tokenize_from_parts(
            s.ctx_vision.get(), chunks.ptr.get(), parts_ptr.data(), parts_ptr.size(), add_bos);
    if (res != 0) {
        set_last_error("mtmd_tokenize_from_parts failed: " + std::to_string(res));
        return 1;
    }

    bitmaps.entries.clear();

    int64_t vit_total_ms = 0;
    size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
    for (size_t i = 0; i < n_chunks; i++) {
        if (s.cancel_flag.load()) return 0;
        auto chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        auto chunk_type = mtmd_input_chunk_get_type(chunk);
        if (chunk_type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            llama_pos new_n_past = s.n_past;
            res = mtmd_helper_eval_chunk_single(
                    s.ctx_vision.get(), s.lctx, chunk, s.n_past, 0, s.n_batch,
                    i == n_chunks - 1, &new_n_past);
            if (res != 0) {
                set_last_error("eval text chunk failed: " + std::to_string(res));
                return 1;
            }
            s.n_past = new_n_past;
        } else {
            float * embd = mbatch ? mtmd_batch_get_output_embd(mbatch.get(), chunk) : nullptr;
            if (!embd) {
                mbatch.reset(mtmd_batch_init(s.ctx_vision.get()));
                res = mtmd_batch_add_chunk(mbatch.get(), chunk);
                if (res != 0) {
                    set_last_error("mtmd_batch_add_chunk failed");
                    return 1;
                }
                for (size_t j = i + 1; j < n_chunks; j++) {
                    auto next_chunk = mtmd_input_chunks_get(chunks.ptr.get(), j);
                    if (mtmd_input_chunk_get_type(next_chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) break;
                    if (mtmd_batch_add_chunk(mbatch.get(), next_chunk) != 0) break;
                }
                int64_t t_enc0 = ggml_time_ms();
                res = mtmd_batch_encode(mbatch.get());
                vit_total_ms += (ggml_time_ms() - t_enc0);
                if (res != 0) {
                    set_last_error("mtmd_batch_encode failed: " + std::to_string(res));
                    return 1;
                }
                embd = mtmd_batch_get_output_embd(mbatch.get(), chunk);
            }
            if (!embd) {
                set_last_error("null image embedding");
                return 1;
            }
            llama_pos new_n_past = s.n_past;
            res = mtmd_helper_decode_image_chunk(
                    s.ctx_vision.get(), s.lctx, chunk, embd, s.n_past, 0, s.n_batch,
                    &new_n_past, nullptr, nullptr);
            if (res != 0) {
                set_last_error("mtmd_helper_decode_image_chunk failed: " + std::to_string(res));
                return 1;
            }
            s.n_past = new_n_past;
        }
    }
    if (out_vit_ms) *out_vit_ms = vit_total_ms;
    return 0;
}

static std::string jstr_to_std(JNIEnv * env, jstring js) {
    if (!js) return "";
    const char * p = env->GetStringUTFChars(js, nullptr);
    if (!p) return "";
    std::string out(p);
    env->ReleaseStringUTFChars(js, p);
    return out;
}

} // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeGetPid(JNIEnv *, jclass) {
    return (jint) getpid();
}

JNIEXPORT void JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeSetPaths(
        JNIEnv * env, jclass, jstring jHomeDir, jstring jTmpDir) {
    std::string home = jstr_to_std(env, jHomeDir);
    std::string tmp  = jstr_to_std(env, jTmpDir);
    if (!home.empty()) setenv("HOME", home.c_str(), 1);
    if (!tmp.empty())  setenv("TMPDIR", tmp.c_str(), 1);
}

JNIEXPORT jstring JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeListDevices(JNIEnv * env, jclass) {
    ensure_backends_loaded();
    std::ostringstream oss;
    size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        if (i > 0) oss << "\n";
        oss << ggml_backend_dev_name(dev) << ": " << ggml_backend_dev_description(dev)
            << " (" << (total_mem / (1024 * 1024)) << " MiB, "
            << (free_mem / (1024 * 1024)) << " MiB free)";
    }
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeLastError(JNIEnv * env, jclass) {
    std::string e = get_last_error();
    return env->NewStringUTF(e.c_str());
}

JNIEXPORT jlong JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeInit(
        JNIEnv * env,
        jclass,
        jobjectArray jargs,
        jboolean mmprojF16,
        jstring jGpuLoadType) {
    try {
        ensure_backends_loaded();
        const int64_t t0 = ggml_time_us();

        // Configure in-process load-time hardware-friendly remap env vars cleanly
        if (mmprojF16) {
            setenv("MTMD_MMPROJ_F16", "1", 1);
        } else {
            unsetenv("MTMD_MMPROJ_F16");
        }
        std::string load_type = jstr_to_std(env, jGpuLoadType);
        if (!load_type.empty()) {
            setenv("LLAMA_GPU_LOAD_TYPE", load_type.c_str(), 1);
        } else {
            unsetenv("LLAMA_GPU_LOAD_TYPE");
        }

        // Build argv vector from Java String[]
        std::vector<std::string> arg_storage;
        arg_storage.emplace_back("edgevlm_jni");
        jsize argc_j = jargs ? env->GetArrayLength(jargs) : 0;
        for (jsize i = 0; i < argc_j; i++) {
            jstring js = (jstring) env->GetObjectArrayElement(jargs, i);
            arg_storage.push_back(jstr_to_std(env, js));
            if (js) env->DeleteLocalRef(js);
        }
        std::vector<char *> argv_ptrs;
        argv_ptrs.reserve(arg_storage.size());
        for (auto & a : arg_storage) argv_ptrs.push_back(a.data());

        common_params params;
        if (!common_params_parse((int) argv_ptrs.size(), argv_ptrs.data(), params, LLAMA_EXAMPLE_MTMD)) {
            set_last_error("common_params_parse failed");
            return 0;
        }
        if (params.model.path.empty() || params.mmproj.path.empty()) {
            set_last_error("missing -m or --mmproj");
            return 0;
        }

        auto sess = std::make_unique<EdgeVlmSession>();
        sess->llama_init = common_init_from_params(params);
        if (!sess->llama_init) {
            set_last_error("common_init_from_params returned null");
            return 0;
        }
        sess->model = sess->llama_init->model();
        sess->lctx  = sess->llama_init->context();
        if (!sess->model || !sess->lctx) {
            set_last_error("model or context null after init");
            return 0;
        }
        sess->vocab     = llama_model_get_vocab(sess->model);
        sess->smpl      = common_sampler_init(sess->model, params.sampling);
        sess->n_threads = params.cpuparams.n_threads;
        sess->n_batch   = params.n_batch;
        sess->batch     = common_batch(sess->lctx);
        sess->tmpls     = common_chat_templates_init(sess->model, params.chat_template);
        sess->use_jinja = params.use_jinja;

        // Initialize vision projector in-process
        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu          = params.mmproj_use_gpu;
        mparams.device           = params.mmproj_device;
        mparams.print_timings    = false;
        mparams.n_threads        = params.cpuparams.n_threads;
        mparams.flash_attn_type  = params.flash_attn_type;
        mparams.warmup           = params.warmup;
        mparams.image_min_tokens = params.image_min_tokens;
        mparams.image_max_tokens = params.image_max_tokens;
        {
            const int n_ubatch = llama_n_ubatch(sess->lctx);
            auto mem = mtmd_get_memory_usage(params.mmproj.path.c_str(), mparams);
            if (mem.use_non_causal && mem.image_max_tokens > n_ubatch) {
                mparams.image_max_tokens = n_ubatch;
                mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_ubatch);
            }
        }
        sess->ctx_vision.reset(mtmd_init_from_file(params.mmproj.path.c_str(), sess->model, mparams));
        if (!sess->ctx_vision) {
            set_last_error("mtmd_init_from_file failed for " + params.mmproj.path);
            return 0;
        }

        // Pre-evaluate system prompt once and snapshot KV + Qwen3.5 GDN/SSM recurrent state
        if (!params.system_prompt.empty()) {
            common_chat_msg sys_msg;
            sys_msg.role    = "system";
            sys_msg.content = params.system_prompt;
            mtmd::bitmaps empty_bmps;
            if (eval_message_with_bitmaps(*sess, sys_msg, empty_bmps, nullptr) != 0) {
                return 0;
            }
        }
        sess->n_sys       = sess->n_past;
        sess->sys_history = sess->chat_history;
        const size_t snap_size = llama_state_seq_get_size(sess->lctx, 0);
        sess->sys_snap.resize(snap_size);
        sess->sys_snap_bytes = llama_state_seq_get_data(
                sess->lctx, sess->sys_snap.data(), sess->sys_snap.size(), 0);

        // Determine active backend tag cleanly for telemetry
        bool has_opencl_dev = false;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            const char * nm = ggml_backend_dev_name(ggml_backend_dev_get(i));
            if (nm && std::strstr(nm, "OpenCL")) has_opencl_dev = true;
        }
        if (params.n_gpu_layers > 0 && has_opencl_dev) {
            sess->backend_tag = load_type.empty() ? "JNI-CL" : ("JNI-CL:" + load_type);
        } else if (params.mmproj_use_gpu && has_opencl_dev) {
            sess->backend_tag = "JNI-CL:ViT";
        } else {
            sess->backend_tag = "JNI-CPU";
        }

        sess->load_s = (ggml_time_us() - t0) / 1e6;
        ALOGI("nativeInit OK pid=%d backend=%s load=%.2fs n_sys=%d state=%zu B",
              (int) getpid(), sess->backend_tag.c_str(), sess->load_s,
              (int) sess->n_sys, sess->sys_snap_bytes);

        return reinterpret_cast<jlong>(sess.release());
    } catch (const std::exception & e) {
        set_last_error(std::string("nativeInit exception: ") + e.what());
        return 0;
    } catch (...) {
        set_last_error("nativeInit unknown exception");
        return 0;
    }
}

JNIEXPORT jstring JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeGetSessionInfo(JNIEnv * env, jclass, jlong handle) {
    auto * s = reinterpret_cast<EdgeVlmSession *>(handle);
    if (!s) return env->NewStringUTF("{}");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{\"pid\":" << (int) getpid()
        << ",\"backend\":" << json_escape(s->backend_tag)
        << ",\"load_s\":" << s->load_s
        << ",\"n_sys\":" << (int) s->n_sys
        << ",\"state_bytes\":" << s->sys_snap_bytes << "}";
    return env->NewStringUTF(oss.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeInferImage(
        JNIEnv * env,
        jclass,
        jlong handle,
        jstring jImagePath,
        jstring jUserPrompt,
        jint maxTokens) {
    auto * s = reinterpret_cast<EdgeVlmSession *>(handle);
    if (!s) {
        return env->NewStringUTF("{\"ok\":false,\"err\":\"null handle\"}");
    }
    std::lock_guard<std::mutex> lk(s->infer_mu);
    try {
        std::string image_path  = jstr_to_std(env, jImagePath);
        std::string user_prompt = jstr_to_std(env, jUserPrompt);
        if (user_prompt.empty()) user_prompt = "描述图片内容。";
        int n_predict = maxTokens > 0 ? (int) maxTokens : 128;

        s->cancel_flag.store(false);
        const int64_t t_start = ggml_time_us();

        // Restore pre-evaluated system prompt state (KV + GDN/SSM recurrent state)
        llama_memory_clear(llama_get_memory(s->lctx), false);
        if (s->sys_snap_bytes > 0) {
            size_t restored = llama_state_seq_set_data(
                    s->lctx, s->sys_snap.data(), s->sys_snap_bytes, 0);
            if (restored != s->sys_snap_bytes) {
                return env->NewStringUTF("{\"ok\":false,\"err\":\"state_restore_failed\"}");
            }
        }
        s->n_past = s->n_sys;
        s->chat_history = s->sys_history;
        common_sampler_reset(s->smpl);

        // Load image bitmap in-process
        auto bmp_res = mtmd_helper_bitmap_init_from_file(
                s->ctx_vision.get(), image_path.c_str(), false, s->init_opt);
        if (!bmp_res.bitmap) {
            std::string err = "load_media_failed: " + image_path;
            return env->NewStringUTF(("{\"ok\":false,\"err\":" + json_escape(err) + "}").c_str());
        }
        mtmd::bitmaps bmps;
        bmps.entries.emplace_back(bmp_res.bitmap);

        common_chat_msg msg;
        msg.role = "user";
        if (user_prompt.find(mtmd_default_marker()) == std::string::npos) {
            msg.content = std::string(mtmd_default_marker()) + user_prompt;
        } else {
            msg.content = user_prompt;
        }

        int64_t vit_ms = 0;
        if (eval_message_with_bitmaps(*s, msg, bmps, &vit_ms) != 0) {
            std::string err = get_last_error();
            return env->NewStringUTF(("{\"ok\":false,\"err\":" + json_escape(err) + "}").c_str());
        }

        // Greedy decoding loop in-process
        std::string generated;
        int n_gen = 0;
        for (int i = 0; i < n_predict; i++) {
            if (s->cancel_flag.load()) break;
            llama_token tok = common_sampler_sample(s->smpl, s->lctx, -1);
            common_sampler_accept(s->smpl, tok, true);
            if (llama_vocab_is_eog(s->vocab, tok)) break;
            generated += common_token_to_piece(s->lctx, tok);
            n_gen++;

            s->batch.clear();
            s->batch.add(tok, s->n_past++, 0, true);
            if (llama_process(s->lctx, LLAMA_PROCESS_TYPE_DECODE, s->batch.get()) != 0) {
                return env->NewStringUTF("{\"ok\":false,\"err\":\"decode_failed\"}");
            }
        }

        const double wall_s = (ggml_time_us() - t_start) / 1e6;
        const int new_toks = (int) (s->n_past - s->n_sys);
        ALOGI("nativeInferImage pid=%d wall=%.3fs vit=%lldms gen=%d n_past=%d",
              (int) getpid(), wall_s, (long long) vit_ms, n_gen, (int) s->n_past);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"ok\":true"
            << ",\"pid\":" << (int) getpid()
            << ",\"backend\":" << json_escape(s->backend_tag)
            << ",\"wall_s\":" << wall_s
            << ",\"vit_ms\":" << vit_ms
            << ",\"gen_toks\":" << n_gen
            << ",\"new_toks\":" << new_toks
            << ",\"n_past\":" << (int) s->n_past
            << ",\"text\":" << json_escape(generated)
            << "}";
        return env->NewStringUTF(oss.str().c_str());
    } catch (const std::exception & e) {
        return env->NewStringUTF(("{\"ok\":false,\"err\":" + json_escape(e.what()) + "}").c_str());
    } catch (...) {
        return env->NewStringUTF("{\"ok\":false,\"err\":\"unknown_exception\"}");
    }
}

JNIEXPORT void JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeCancel(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<EdgeVlmSession *>(handle);
    if (s) s->cancel_flag.store(true);
}

JNIEXPORT void JNICALL
Java_com_kuaishou_edgevlm_EdgeVlmJni_nativeRelease(JNIEnv *, jclass, jlong handle) {
    auto * s = reinterpret_cast<EdgeVlmSession *>(handle);
    if (s) {
        s->cancel_flag.store(true);
        std::unique_lock<std::mutex> lk(s->infer_mu);
        lk.unlock();
        ALOGI("nativeRelease pid=%d backend=%s", (int) getpid(), s->backend_tag.c_str());
        delete s;
    }
}

} // extern "C"
