package com.kuaishou.edgevlm;

/**
 * In-process JNI bridge executing Qwen3.5-0.8B VLM (llama.cpp + mtmd + KleidiAI + Adreno 750 OpenCL)
 * directly inside the Android application's single main process (zero child processes / ProcessBuilder).
 */
public final class EdgeVlmJni {

    public static final boolean LOADED;
    public static final boolean HAS_OPENCL;
    public static final String LOADED_LIB;
    public static final String LOAD_ERROR;

    static {
        boolean ok = false;
        boolean ocl = false;
        String lib = "";
        String err = "";
        try {
            System.loadLibrary("omp");
        } catch (Throwable ignored) { }
        try {
            // Primary: ARMv8.6 + i8mm + KleidiAI + Adreno 750 OpenCL + Load-Time F16/Q8_0 remap
            System.loadLibrary("edgevlm_jni");
            ok = true;
            ocl = true;
            lib = "libedgevlm_jni.so (OpenCL+KleidiAI)";
        } catch (Throwable e1) {
            try {
                // Fallback for devices without system /vendor/lib64/libOpenCL.so: pure ARMv8.6 KleidiAI CPU
                System.loadLibrary("edgevlm_jni_cpu");
                ok = true;
                ocl = false;
                lib = "libedgevlm_jni_cpu.so (KleidiAI CPU)";
                err = "OpenCL lib unavailable, fell back to CPU JNI: " + e1.getMessage();
            } catch (Throwable e2) {
                ok = false;
                err = "edgevlm_jni=" + e1 + " | edgevlm_jni_cpu=" + e2;
            }
        }
        LOADED = ok;
        HAS_OPENCL = ocl;
        LOADED_LIB = lib;
        LOAD_ERROR = err;
    }

    private EdgeVlmJni() { }

    /** Returns native getpid() to verify execution inside the exact Android app main process PID. */
    public static native int nativeGetPid();

    /** Sets HOME/TMPDIR in-process before OpenCL kernel cache initialization. */
    public static native void nativeSetPaths(String homeDir, String tmpDir);

    /** Lists all loaded ggml compute backends (e.g. GPUOpenCL: QUALCOMM Adreno(TM) 750, CPU). */
    public static native String nativeListDevices();

    /** Returns the last native error message if nativeInit returned 0. */
    public static native String nativeLastError();

    /**
     * Loads model.gguf + mmproj.gguf in-process and snapshots the pre-evaluated system prompt KV/SSM state.
     *
     * @param cliArgs      llama-mtmd-cli compatible argument array
     * @param mmprojF16    true -> remap IQ4_XS/Q4_K vision tower to native Adreno F16 at load time
     * @param gpuLoadType  "" | "F16" | "Q8_0" -> remap LLM weights to native Adreno type at load time
     * @return native session pointer (>0) or 0 on failure
     */
    public static native long nativeInit(String[] cliArgs, boolean mmprojF16, String gpuLoadType);

    /** Returns session metadata JSON: {"pid":...,"backend":...,"load_s":...,"n_sys":...,"state_bytes":...}. */
    public static native String nativeGetSessionInfo(long handle);

    /**
     * Executes single-image multimodal inference in-process using the snapshotted system-prompt state.
     * Returns JSON: {"ok":true,"pid":...,"backend":...,"wall_s":...,"vit_ms":...,"gen_toks":...,"new_toks":...,"text":"..."}.
     */
    public static native String nativeInferImage(long handle, String imagePath, String userPrompt, int maxTokens);

    /** Signals cancellation for an ongoing nativeInferImage call. */
    public static native void nativeCancel(long handle);

    /** Releases all model, vision projector, KV/SSM snapshot, and GPU/CPU allocations. */
    public static native void nativeRelease(long handle);
}
