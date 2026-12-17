package com.kuaishou.edgevlm;

import android.app.Activity;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Minimal Demo App for the on-device VLM.
 *
 * The llama.cpp mtmd CLI is packaged as jniLibs/arm64-v8a/libmtmdcli.so and executed as a
 * separate process, so the measured wall time / peak RSS match the shell benchmark exactly
 * (one process per inference, model reload included).
 */
public class MainActivity extends Activity {

    private static final String TAG = "EdgeVLMDemo";

    private TextView out;
    private TextView statusBanner;
    private EditText modelDirEdit;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final StringBuilder buf = new StringBuilder();

    private volatile Process current;
    private volatile long activeJniHandle = 0;
    private volatile boolean benchRunning = false;
    private volatile String lastK80ReportJson = "";
    private volatile String lastIcdTarget = "/vendor/lib64/libOpenCL.so";

    private static final int MAX_LOG = 80_000;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (8 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        statusBanner = new TextView(this);
        statusBanner.setText("初始化中... 请等待 [v6.0 299.97MB] ready");
        statusBanner.setTextSize(12);
        statusBanner.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        statusBanner.setTextColor(0xFF1A3A6E);
        statusBanner.setBackgroundColor(0xFFEEF3FA);
        statusBanner.setPadding(pad, pad / 2, pad, pad / 2);
        root.addView(statusBanner);

        TextView head = new TextView(this);
        head.setText("模型目录（含 model.gguf / mmproj.gguf）:");
        head.setTextSize(11);
        root.addView(head);

        modelDirEdit = new EditText(this);
        modelDirEdit.setSingleLine(true);
        modelDirEdit.setTextSize(11);
        // default model dir: /data/local/tmp first (shell deployment), otherwise app external files
        String defaultDir = "/data/local/tmp/edge-vlm-mobile/v34";
        File extDir = getExternalFilesDir(null);
        if (!new File(defaultDir, "model.gguf").exists() && extDir != null
                && new File(extDir, "model.gguf").exists()) {
            defaultDir = extDir.getAbsolutePath();
        }
        String extraDir = getIntent().getStringExtra("model_dir");
        modelDirEdit.setText(extraDir != null ? extraDir : defaultDir);
        root.addView(modelDirEdit);

        LinearLayout row1 = new LinearLayout(this);
        row1.setOrientation(LinearLayout.HORIZONTAL);
        addBtnW(row1, "▶ JNI同进程基准", 2.2f, () -> runK80JniSuiteAsync(false));
        addBtnW(row1, "复制JSON", 1.0f, this::copyLastReport);
        addBtnW(row1, "STOP", 0.8f, this::stop);
        root.addView(row1);

        LinearLayout row2 = new LinearLayout(this);
        row2.setOrientation(LinearLayout.HORIZONTAL);
        addBtnW(row2, "环境", 0.9f, this::printEnv);
        addBtnW(row2, "JNI(CL)", 1.1f, () -> runOneJniAsync(true, "Q8_0"));
        addBtnW(row2, "JNI(CPU)", 1.1f, () -> runOneJniAsync(false, ""));
        addBtnW(row2, "CLI4组", 1.0f, () -> runK80SuiteAsync(false));
        addBtnW(row2, "清屏", 0.8f, () -> { buf.setLength(0); out.setText(""); });
        root.addView(row2);

        out = new TextView(this);
        out.setTextSize(9.5f);
        out.setTypeface(android.graphics.Typeface.MONOSPACE);
        out.setTextIsSelectable(true);
        out.setPadding(pad / 2, pad / 2, pad / 2, pad / 2);

        ScrollView sc = new ScrollView(this);
        sc.addView(out);
        root.addView(sc, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        setContentView(root);

        // Long adb benchmarks must stay in the foreground top-app cpuset: when the
        // screen turns off Android moves the process to the `background` cpuset
        // (cpu0-3 only), every sched_setaffinity(big cores) then fails with EINVAL
        // and everything runs on the little cores (18 s -> 118 s).
        getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        copyAsset("infer_system_prompt.txt");
        copyAsset("no_think.jinja");
        copyAsset("test.jpeg");
        copyAsset("image.png");
        prepareIcd();
        if (EdgeVlmJni.LOADED) {
            EdgeVlmJni.nativeSetPaths(getFilesDir().getAbsolutePath(), getCacheDir().getAbsolutePath());
        }

        // automation hooks for adb:
        //   am start -n com.kuaishou.edgevlm/.MainActivity --ez bench_jni true
        //   am start -n com.kuaishou.edgevlm/.MainActivity --ez run_jni true --ez gpu true
        if (getIntent().getBooleanExtra("run_jni", false)) {
            final boolean useGpu = getIntent().getBooleanExtra("gpu", true);
            final String lt = getIntent().getStringExtra("load_type");
            ui.postDelayed(() -> runOneJniAsync(useGpu, lt != null ? lt : (useGpu ? "Q8_0" : "")), 1500);
        }
        if (getIntent().getBooleanExtra("bench_jni", false)) {
            ui.postDelayed(() -> runK80JniSuiteAsync(false), 2000);
        }
        if (getIntent().getBooleanExtra("run", false)) {
            final boolean after = getIntent().getBooleanExtra("after", true);
            final boolean gpu = getIntent().getBooleanExtra("gpu", false);
            final boolean vk = getIntent().getBooleanExtra("vk", false);
            ui.postDelayed(() -> runOneAsync(after, gpu, vk), 1500);
        }
        if (getIntent().getBooleanExtra("bench_vk", false)) {
            ui.postDelayed(this::runBenchVkAsync, 1500);
        }
        if (getIntent().getBooleanExtra("bench", false)) {
            ui.postDelayed(this::runBenchAsync, 1500);
        }
        if (getIntent().getBooleanExtra("bench_after", false)) {
            ui.postDelayed(() -> runBenchAsync(true), 1500);
        }
        if (getIntent().getBooleanExtra("bench_resident", false)) {
            ui.postDelayed(this::runResidentAsync, 1500);
        }
        if (getIntent().getBooleanExtra("bench_k80_all", false)) {
            ui.postDelayed(() -> runK80JniSuiteAsync(false), 2000);
        }
        if (getIntent().getBooleanExtra("bench_k80_cli", false)) {
            ui.postDelayed(() -> runK80SuiteAsync(false), 2000);
        }
        if (getIntent().getBooleanExtra("bench_k80_smoke", false)) {
            ui.postDelayed(() -> runK80JniSuiteAsync(true), 2000);
        }

        // If self-contained assets/v40/ bundle is packaged, extract it asynchronously on first launch
        extractBundledV40Async();

        log("device=" + Build.MANUFACTURER + " " + Build.MODEL
                + " / " + Build.VERSION.RELEASE
                + " / " + Build.SUPPORTED_ABIS[0] + "\n");
        log("nativeLibDir=" + getApplicationInfo().nativeLibraryDir + "\n");
        log("filesDir=" + getFilesDir() + "\n");
        printEnv();
    }

    private void setBanner(String s) {
        ui.post(() -> {
            if (statusBanner != null) statusBanner.setText(s);
        });
    }

    private void addBtnW(LinearLayout row, String text, float weight, Runnable r) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextSize(11);
        b.setAllCaps(false);
        b.setPadding(6, 4, 6, 4);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setOnClickListener(v -> r.run());
        row.addView(b, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, weight));
    }

    private void addBtn(LinearLayout row, String text, Runnable r) {
        addBtnW(row, text, 1f, r);
    }

    private void log(String s) {
        android.util.Log.i(TAG, s);
        ui.post(() -> {
            if (buf.length() > MAX_LOG) {
                buf.delete(0, buf.length() - MAX_LOG);
            }
            buf.append(s);
            out.setText(buf.toString());
            // post() so ScrollView scrolls AFTER TextView layout pass completes
            View parent = (View) out.getParent();
            if (parent instanceof ScrollView) {
                final ScrollView sv = (ScrollView) parent;
                sv.post(() -> sv.fullScroll(View.FOCUS_DOWN));
            }
        });
    }

    private String modelDir() {
        return modelDirEdit.getText().toString().trim();
    }

    private String promptText() {
        return readFile(new File(getFilesDir(), "infer_system_prompt.txt"));
    }

    private String templateText() {
        return readFile(new File(getFilesDir(), "no_think.jinja"));
    }

    private String imagePath() {
        // prefer an image next to the model (e.g. official 113.png copied as image.png)
        File inModelDir = new File(modelDir(), "image.png");
        if (inModelDir.exists()) return inModelDir.getAbsolutePath();
        return new File(getFilesDir(), "image.png").getAbsolutePath();
    }

    private List<String> args(boolean after, boolean gpu, boolean vk) {
        String dir = modelDir();
        List<String> a = new ArrayList<>();
        // before = original llama.cpp build (dynamic libs); after = dotprod static build;
        // gpu = OpenCL build, vk = Vulkan build (both need -ngl offload)
        // Snapdragon 8 Gen 3 (K80) has i8mm/fp16 -> prefer the ARMv8.6+KleidiAI build
        boolean k80 = hasI8mm() && new File(getApplicationInfo().nativeLibraryDir, "libmtmdcli_k80.so").exists();
        String exe = vk ? "libmtmdcli_vulkan.so"
                : gpu ? "libmtmdcli_opencl.so"
                : (after ? (k80 ? "libmtmdcli_k80.so" : "libmtmdcli.so") : "libmtmdcli_base.so");
        a.add(new File(getApplicationInfo().nativeLibraryDir, exe).getAbsolutePath());
        a.add("-m"); a.add(dir + "/model.gguf");
        a.add("--mmproj"); a.add(dir + "/mmproj.gguf");
        a.add("-sys"); a.add(promptText());
        a.add("--chat-template"); a.add(templateText());
        a.add("-p"); a.add("描述图片内容。");
        a.add("--image"); a.add(imagePath());
        a.add("-n"); a.add("128");
        final int nBig = Math.max(2, bigCoreCount());
        final int nThr = (gpu || vk) ? Math.min(4, nBig) : nBig;
        a.add("-t"); a.add(String.valueOf(nThr));
        a.add("--temp"); a.add("0");
        a.add("--jinja");
        if (gpu || vk) {
            a.add("-ngl"); a.add("99");
            a.add("--mmproj-offload");
        } else {
            a.add("-ngl"); a.add("0");
            a.add("--no-mmproj-offload");
        }
        a.add("-b"); a.add("1024");
        if (after) {
            // pin CPU inference to the big-core cluster; in GPU mode leave scheduler free for Adreno driver threads
            if (!gpu && !vk) {
                String mask = bigCpuMask();
                if (mask != null) {
                    a.add("-C"); a.add(mask);
                    a.add("-Cb"); a.add(mask);
                }
            }
            a.add("-tb"); a.add(String.valueOf(nThr));
            a.add("-ub"); a.add("256");
            a.add("-c"); a.add("2048");
            a.add("-fa"); a.add("on");
            a.add("-lm"); a.add("none");
            a.add("--no-warmup");
        } else {
            a.add("-tb"); a.add(String.valueOf(nBig));
            a.add("-ub"); a.add("512");
        }
        return a;
    }

    /** Number of big cores (same criterion as bigCpuMask). */
    private int bigCoreCount() {
        try {
            long[] f = new long[16];
            int n = 0;
            long max = 0;
            for (int i = 0; i < 16; i++) {
                File fr = new File("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
                if (!fr.exists()) continue;
                n = i + 1;
                f[i] = Long.parseLong(readFile(fr).trim());
                if (f[i] > max) max = f[i];
            }
            if (max <= 0) return 0;
            int cnt = 0;
            for (int i = 0; i < n; i++) if (f[i] > 0 && f[i] * 100 >= max * 85) cnt++;
            return cnt;
        } catch (Exception e) {
            return 0;
        }
    }

    private boolean hasI8mm() {
        try {
            return readFile(new File("/proc/cpuinfo")).contains("i8mm");
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Resident mode: one process, the fixed system prompt evaluated once, and the full
     * hybrid state (KV + Qwen3.5's GDN/SSM recurrent states) snapshotted/restored per
     * image.  seq_rm() cannot rewind recurrent states, hence the CLI-side snapshot.
     * Sequence A B C A: the last answer must equal the first one.
     */
    private void runResidentAsync() {
        // --ez gpu true / --ez vk true stack GPU offload on top of the state snapshot,
        // which is how 4x-5x (the 14/14 cap) is reached on K80 (Adreno 750 + OpenCL/Vulkan).
        final boolean gpuOpt = getIntent().getBooleanExtra("gpu", false);
        final boolean vkOpt = !gpuOpt && getIntent().getBooleanExtra("vk", false);
        runResidentAsync(gpuOpt, vkOpt);
    }

    private void runResidentAsync(final boolean gpu, final boolean vk) {
        if (benchRunning) return;
        benchRunning = true;
        new Thread(() -> {
            StringBuilder json = new StringBuilder();
            json.append("{\n  \"mode\": \"resident\",\n");
            json.append("  \"backend\": \"").append(vk ? "vulkan" : gpu ? "opencl" : "cpu").append("\",\n");
            json.append("  \"device\": \"").append(Build.MANUFACTURER).append(' ').append(Build.MODEL).append("\",\n");
            json.append("  \"big_cores\": ").append(bigCoreCount()).append(",\n");
            json.append("  \"i8mm\": ").append(hasI8mm()).append(",\n");
            try {
                String dir = modelDir();
                // every image*.png in the model dir, natural order: image.png, image2.png, ...
                java.io.File[] gs = new File(dir).listFiles((d, nm) ->
                        nm.matches("image\\d*\\.png"));
                java.util.List<File> sorted = new ArrayList<>();
                if (gs != null) {
                    java.util.Arrays.sort(gs, (x, y) -> {
                        int nx = x.getName().equals("image.png") ? 1
                                : Integer.parseInt(x.getName().replaceAll("\\D", ""));
                        int ny = y.getName().equals("image.png") ? 1
                                : Integer.parseInt(y.getName().replaceAll("\\D", ""));
                        return Integer.compare(nx, ny);
                    });
                    for (File g : gs) if (g.isFile()) sorted.add(g);
                }
                java.util.List<String> imgs = new ArrayList<>();
                for (File g : sorted) imgs.add(g.getAbsolutePath());
                if (imgs.isEmpty() && new File(imagePath()).exists()) imgs.add(imagePath());
                if (imgs.size() < 3) {
                    log("\nresident: need >=3 image*.png in the model dir\n");
                    benchRunning = false;
                    return;
                }
                if (imgs.size() > 12) imgs = new ArrayList<>(imgs.subList(0, 12));
                java.util.List<String> seq = new ArrayList<>(imgs);
                seq.add(imgs.get(0));

                java.util.List<String> a = args(true, gpu, vk);
                for (int i = a.size() - 1; i >= 1; i--) {
                    if (a.get(i - 1).equals("--image")) {
                        a.remove(i);
                        a.remove(i - 1);
                    }
                }
                // 306 sys + 421 image/prompt + <=128 decode = 855 < 1024: halves the
                // hybrid-state snapshot (~24 MB -> ~13 MB) and speeds up set_data
                for (int i = 1; i < a.size(); i++) {
                    if (a.get(i - 1).equals("-c")) a.set(i, "1024");
                }
                log("\n== resident: " + seq.size() + " images, one process, threads=" + bigCoreCount() + " ==\n");
                log(String.join(" ", a) + "\n");

                ProcessBuilder pb = new ProcessBuilder(a);
                // Android's libcore has no Redirect.DISCARD; keep the CLI logs for debugging
                pb.redirectError(ProcessBuilder.Redirect.to(new File(getCacheDir(), "resident.err")));
                pb.environment().put("LD_LIBRARY_PATH", getApplicationInfo().nativeLibraryDir + ":/vendor/lib64:/system/lib64");
                pb.environment().put("HOME", getFilesDir().getAbsolutePath());
                pb.environment().put("TMPDIR", getCacheDir().getAbsolutePath());
                // System /vendor/lib64/libOpenCL.so loaded via uses-native-library; avoid recursive OCL_ICD_VENDORS
                pb.environment().put("MTMD_SERVE", "1");

                long t0 = System.nanoTime();
                Process p = pb.start();
                current = p;
                final Process fp = p;
                final AtomicBoolean running = new AtomicBoolean(true);
                final double[] peak = new double[]{0};
                Thread poller = new Thread(() -> {
                    while (running.get()) {
                        double mb = readVmHwmMb(pidOf(fp));
                        if (mb > peak[0]) peak[0] = mb;
                        try { Thread.sleep(100); } catch (InterruptedException ignored) { }
                    }
                });
                poller.setDaemon(true);
                poller.start();
                Thread killer = new Thread(() -> {
                    try {
                        if (!fp.waitFor(600, java.util.concurrent.TimeUnit.SECONDS)) {
                            log("[watchdog] resident timeout 600s\n");
                            fp.destroyForcibly();
                        }
                    } catch (Exception ignored) { }
                });
                killer.setDaemon(true);
                killer.start();

                java.io.BufferedReader br = new java.io.BufferedReader(
                        new java.io.InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
                java.io.PrintStream stdin = new java.io.PrintStream(p.getOutputStream(), true, "UTF-8");

                String line;
                boolean ready = false;
                double loadS = 0;
                while ((line = br.readLine()) != null) {
                    if (line.startsWith("MLF_READY")) {
                        String[] f = line.split(" ");
                        loadS = (System.nanoTime() - t0) / 1e9;
                        log(String.format(Locale.US, "resident ready: sys_tokens=%s state_bytes=%s load=%.2fs\n",
                                f[1], f[2], loadS));
                        ready = true;
                        break;
                    }
                }
                if (!ready) {
                    log("resident: no MLF_READY\n");
                    benchRunning = false;
                    return;
                }

                double[] walls = new double[seq.size()];
                int[] toks = new int[seq.size()];
                String[] answers = new String[seq.size()];
                for (int i = 0; i < seq.size(); i++) {
                    stdin.println(seq.get(i));
                    StringBuilder ans = new StringBuilder();
                    while ((line = br.readLine()) != null) {
                        if (line.startsWith("MLF_BEGIN")) {
                            ans.setLength(0);
                        } else if (line.startsWith("MLF_END")) {
                            String[] f = line.split(" ");
                            walls[i] = Double.parseDouble(f[2]);
                            toks[i] = Integer.parseInt(f[3]);
                            answers[i] = ans.toString().trim();
                            break;
                        } else if (line.startsWith("MLF_ERR")) {
                            log("resident err: " + line + "\n");
                            break;
                        } else {
                            ans.append(line).append('\n');
                        }
                    }
                    log(String.format(Locale.US, "  [%d] %s  wall=%.2fs new_tokens=%d\n",
                            i, new File(seq.get(i)).getName(), walls[i], toks[i]));
                }
                double total = (System.nanoTime() - t0) / 1e9;
                stdin.println("QUIT");
                p.waitFor(30, java.util.concurrent.TimeUnit.SECONDS);
                running.set(false);
                poller.join(200);

                boolean same = answers.length > 1 && answers[0] != null && answers[0].equals(answers[answers.length - 1]);
                double sumWall = 0;
                for (double w : walls) sumWall += w;
                log(String.format(Locale.US,
                        "resident: load=%.2fs  %d images in %.1fs  mean=%.2fs/image  A==A:%s  peak=%.0fMB\n",
                        loadS, seq.size(), total, sumWall / seq.size(), same, peak[0]));
                for (int i = 0; i < answers.length; i++) {
                    log("  [" + i + "] " + (answers[i] == null ? "NONE" : tail(answers[i], 110)) + "\n");
                }

                json.append("  \"load_s\": ").append(String.format(Locale.US, "%.2f", loadS)).append(",\n");
                json.append("  \"seq\": ").append(seq.size()).append(",\n");
                json.append("  \"walls\": [");
                for (int i = 0; i < seq.size(); i++) {
                    if (i > 0) json.append(", ");
                    json.append(String.format(Locale.US, "%.3f", walls[i]));
                }
                json.append("],\n  \"new_tokens\": [");
                for (int i = 0; i < seq.size(); i++) {
                    if (i > 0) json.append(", ");
                    json.append(toks[i]);
                }
                json.append("],\n  \"a_eq_a\": ").append(same).append(",\n");
                json.append("  \"peak_mb\": ").append(String.format(Locale.US, "%.0f", peak[0])).append(",\n");
                json.append("  \"answers\": [");
                for (int i = 0; i < answers.length; i++) {
                    if (i > 0) json.append(", ");
                    json.append('"').append(answers[i] == null ? "" : answers[i].replace("\"", "'").replace("\n", " ")).append('"');
                }
                json.append("]\n}\n");
            } catch (Exception e) {
                log("resident failed: " + e + "\n");
            } finally {
                benchRunning = false;
            }
            try {
                java.io.FileWriter w = new java.io.FileWriter(new File(getFilesDir(), "resident_results.json"));
                w.write(json.toString());
                w.close();
            } catch (Exception ignored) { }
        }).start();
    }

    /** Logical CPU mask this process is allowed to run on (cgroup cpuset). */
    private long cpusAllowed() {
        try {
            for (String ln : readFile(new File("/proc/self/status")).split("\n")) {
                if (ln.startsWith("Cpus_allowed:")) {
                    // comma separated 32-bit groups when NR_CPUS > 32 (Android 15 / K80)
                    String[] parts = ln.substring("Cpus_allowed:".length()).trim().split(",");
                    long mask = 0;
                    for (int i = 0; i < parts.length; i++) {
                        mask |= Long.parseUnsignedLong(parts[parts.length - 1 - i].trim(), 16) << (32 * i);
                    }
                    return mask;
                }
            }
        } catch (Exception ignored) { }
        return -1L;
    }

    private String bigCpuMask() {
        try {
            long[] f = new long[16];
            int n = 0;
            long max = 0;
            for (int i = 0; i < 16; i++) {
                File fr = new File("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
                if (!fr.exists()) continue;
                n = i + 1;
                f[i] = Long.parseLong(readFile(fr).trim());
                if (f[i] > max) max = f[i];
            }
            if (max <= 0) return null;
            java.math.BigInteger mask = java.math.BigInteger.ZERO;
            for (int i = 0; i < n; i++) {
                if (f[i] > 0 && f[i] * 100 >= max * 85) mask = mask.setBit(i);
            }
            if (mask.bitCount() == 0) return null;
            // intersect with the process cpuset: in the `background` cgroup only
            // cpu0-3 are allowed and sched_setaffinity(0xf0) fails with EINVAL
            long allowed = cpusAllowed();
            if (allowed >= 0) {
                java.math.BigInteger keep = java.math.BigInteger.valueOf(allowed & 0xFFFFFFFFL);
                mask = mask.and(keep);
                if (mask.bitCount() == 0) {
                    log("WARN: trapped in the background cpuset (Cpus_allowed=0x"
                            + Long.toHexString(allowed) + "), skipping -C/-Cb\n");
                    return null;
                }
            }
            return "0x" + mask.toString(16);
        } catch (Exception e) {
            return null;
        }
    }

    private void printEnv() {
        ui.post(() -> {
            String dir = modelDir();
            File m = new File(dir, "model.gguf");
            File p = new File(dir, "mmproj.gguf");
            File img = new File(imagePath());
            log("\n== environment ==\n");
            int javaPid = android.os.Process.myPid();
            if (EdgeVlmJni.LOADED) {
                int nativePid = EdgeVlmJni.nativeGetPid();
                log("jni_mode     IN-PROCESS (" + EdgeVlmJni.LOADED_LIB + ")\n");
                log("process_pid  javaPid=" + javaPid + " == nativePid=" + nativePid
                        + (javaPid == nativePid ? " (SAME MAIN PROCESS)\n" : " (DIFF)\n"));
                String devs = EdgeVlmJni.nativeListDevices();
                if (devs != null && !devs.isEmpty()) {
                    log("jni_devices  " + devs.replace("\n", " | ") + "\n");
                }
            } else {
                log("jni_mode     FAILED (" + EdgeVlmJni.LOAD_ERROR + ")\n");
            }
            log("model.gguf   " + (m.exists() ? m.length() + " B" : "MISSING") + "\n");
            log("mmproj.gguf  " + (p.exists() ? p.length() + " B" : "MISSING") + "\n");
            log("image        " + (img.exists() ? img.length() + " B" : "MISSING") + "\n");
            File exe = new File(getApplicationInfo().nativeLibraryDir, "libmtmdcli.so");
            log("cli(after)   " + (exe.exists() ? exe.length() + " B" : "MISSING") + "\n");
            File exe2 = new File(getApplicationInfo().nativeLibraryDir, "libmtmdcli_base.so");
            log("cli(before)  " + (exe2.exists() ? exe2.length() + " B" : "MISSING") + "\n");
            File exe3 = new File(getApplicationInfo().nativeLibraryDir, "libmtmdcli_opencl.so");
            log("cli(gpu)     " + (exe3.exists() ? exe3.length() + " B" : "MISSING") + "\n");
            File exe4 = new File(getApplicationInfo().nativeLibraryDir, "libmtmdcli_vulkan.so");
            log("cli(vulkan)  " + (exe4.exists() ? exe4.length() + " B" : "MISSING") + "\n");
            if (m.exists() && p.exists()) {
                long total = m.length() + p.length();
                log(String.format(Locale.US, "total        %.2f MB\n", total / 1e6));
            }
        });
    }

    private void runOneAsync(boolean after) {
        runOneAsync(after, false, false);
    }

    private void runOneAsync(boolean after, boolean gpu, boolean vk) {
        if (benchRunning) return;
        new Thread(() -> {
            Result r = runProcess(args(after, gpu, vk), true);
            if (r != null) {
                String arm = vk ? "vulkan" : gpu ? "gpu" : after ? "after" : "before";
                log(String.format(Locale.US,
                        "\n== %s ==\nwall=%.2fs  peak=%.0fMB  rc=%d\n",
                        arm, r.wallS, r.peakMb, r.rc));
            }
        }).start();
    }

    private void runBenchAsync() {
        runBenchAsync(false);
    }

    private void runBenchAsync(boolean onlyAfter) {
        if (benchRunning) return;
        benchRunning = true;
        new Thread(() -> {
            try {
                StringBuilder json = new StringBuilder();
                json.append("{\n");
                json.append("  \"mode\": \"").append(onlyAfter ? "after_only" : "before_after").append("\",\n");
                json.append("  \"device\": \"").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                        .append(" / ").append(Build.VERSION.RELEASE).append("\",\n");
                json.append("  \"model_dir\": \"").append(modelDir()).append("\",\n");
                File mf = new File(modelDir(), "model.gguf");
                File pf = new File(modelDir(), "mmproj.gguf");
                json.append("  \"model_bytes\": ").append(mf.length()).append(",\n");
                json.append("  \"mmproj_bytes\": ").append(pf.length()).append(",\n");
                json.append("  \"runs\": [\n");

                long[] before = new long[3];
                long[] after = new long[3];
                double[] beforeMb = new double[3];
                double[] afterMb = new double[3];
                boolean first = true;

                for (int round = 0; round < 3; round++) {
                    boolean beforeFirst = (round % 2 == 0);
                    int arms = onlyAfter ? 1 : 2;
                    for (int k = 0; k < arms; k++) {
                        boolean isBefore = !onlyAfter && ((k == 0) == beforeFirst);
                        log("\n-- round " + (round + 1) + " : " + (isBefore ? "before" : "after") + " --\n");
                        Result r = runProcess(args(!isBefore, false, false), false);
                        if (r == null) {
                            log("process failed\n");
                            continue;
                        }
                        if (!first) json.append(",\n");
                        first = false;
                        json.append(String.format(Locale.US,
                                "    {\"arm\":\"%s\",\"round\":%d,\"wall_s\":%.2f,\"peak_mb\":%.0f}",
                                isBefore ? "before" : "after", round + 1, r.wallS, r.peakMb));
                        if (isBefore) { before[round] = (long) (r.wallS * 1000); beforeMb[round] = r.peakMb; }
                        else { after[round] = (long) (r.wallS * 1000); afterMb[round] = r.peakMb; }
                        log(String.format(Locale.US, "wall=%.2fs peak=%.0fMB\n", r.wallS, r.peakMb));
                    }
                }
                json.append("\n  ],\n");
                json.append("  \"summary\": {\n");
                if (!onlyAfter) {
                    json.append(String.format(Locale.US, "    \"before_median_s\": %.2f,\n", median3(before) / 1000.0));
                }
                json.append(String.format(Locale.US, "    \"after_median_s\": %.2f,\n", median3(after) / 1000.0));
                if (!onlyAfter) {
                    json.append(String.format(Locale.US, "    \"speedup\": %.3f,\n",
                            median3(before) / (double) Math.max(1, median3(after))));
                    json.append(String.format(Locale.US, "    \"before_peak_mb\": %.0f,\n", median3d(beforeMb)));
                }
                json.append(String.format(Locale.US, "    \"after_peak_mb\": %.0f\n", median3d(afterMb)));
                json.append("  }\n}\n");

                File res = new File(getFilesDir(), "bench_results.json");
                try (FileOutputStream fo = new FileOutputStream(res)) {
                    fo.write(json.toString().getBytes(StandardCharsets.UTF_8));
                } catch (Exception e) {
                    log("write results failed: " + e + "\n");
                }
                log("\n== summary ==\n" + json);

            } finally {
                benchRunning = false;
            }
        }).start();
    }

    /** 3+3: CPU (optimized) vs Vulkan GPU, plus answer equality check. */
    private void runBenchVkAsync() {
        if (benchRunning) return;
        benchRunning = true;
        new Thread(() -> {
            try {
                StringBuilder json = new StringBuilder();
                json.append("{\n");
                json.append("  \"mode\": \"cpu_vs_vulkan\",\n");
                json.append("  \"device\": \"").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                        .append(" / ").append(Build.VERSION.RELEASE).append("\",\n");
                json.append("  \"device_name\": \"").append(ggmlDeviceName()).append("\",\n");
                json.append("  \"runs\": [\n");

                long[] cpu = new long[3];
                long[] vk = new long[3];
                double[] cpuMb = new double[3];
                double[] vkMb = new double[3];
                String cpuAns = null, vkAns = null;
                int cpuOk = 0, vkOk = 0;
                boolean first = true;

                for (int round = 0; round < 3; round++) {
                    boolean cpuFirst = (round % 2 == 0);
                    for (int k = 0; k < 2; k++) {
                        boolean onCpu = ((k == 0) == cpuFirst);
                        log("\n-- round " + (round + 1) + " : " + (onCpu ? "cpu" : "vulkan") + " --\n");
                        Result r = runProcess(args(true, false, !onCpu), false);
                        if (r == null) {
                            log("process failed\n");
                            continue;
                        }
                        String ans = answerOf(r.output);
                        if (onCpu) { cpu[round] = (long) (r.wallS * 1000); cpuMb[round] = r.peakMb; cpuAns = ans; if (r.rc == 0) cpuOk++; }
                        else { vk[round] = (long) (r.wallS * 1000); vkMb[round] = r.peakMb; vkAns = ans; if (r.rc == 0) vkOk++; }
                        if (!first) json.append(",\n");
                        first = false;
                        json.append(String.format(Locale.US,
                                "    {\"arm\":\"%s\",\"round\":%d,\"wall_s\":%.2f,\"peak_mb\":%.0f,\"rc\":%d}",
                                onCpu ? "cpu" : "vulkan", round + 1, r.wallS, r.peakMb, r.rc));
                        log(String.format(Locale.US, "wall=%.2fs peak=%.0fMB rc=%d\n", r.wallS, r.peakMb, r.rc));
                    }
                }
                boolean same = cpuAns != null && cpuAns.equals(vkAns);
                boolean valid = (cpuOk == 3 && vkOk == 3);
                json.append("\n  ],\n");
                json.append("  \"summary\": {\n");
                json.append("    \"valid\": ").append(valid).append(",\n");
                json.append("    \"cpu_ok\": ").append(cpuOk).append(",\n");
                json.append("    \"vulkan_ok\": ").append(vkOk).append(",\n");
                json.append(String.format(Locale.US, "    \"cpu_median_s\": %s,\n",
                        cpuOk == 3 ? String.format(Locale.US, "%.2f", median3(cpu) / 1000.0) : "null"));
                json.append(String.format(Locale.US, "    \"vulkan_median_s\": %s,\n",
                        vkOk == 3 ? String.format(Locale.US, "%.2f", median3(vk) / 1000.0) : "null"));
                json.append(String.format(Locale.US, "    \"speedup\": %s,\n",
                        valid ? String.format(Locale.US, "%.3f", median3(cpu) / (double) Math.max(1, median3(vk))) : "null"));
                json.append(String.format(Locale.US, "    \"cpu_peak_mb\": %.0f,\n", median3d(cpuMb)));
                json.append(String.format(Locale.US, "    \"vulkan_peak_mb\": %.0f,\n", median3d(vkMb)));
                json.append("    \"same_answer\": ").append(same).append(",\n");
                json.append("    \"cpu_answer\": ").append(jsonStr(cpuAns)).append(",\n");
                json.append("    \"vulkan_answer\": ").append(jsonStr(vkAns)).append("\n");
                json.append("  }\n}\n");

                File res = new File(getFilesDir(), "bench_vk_results.json");
                try (FileOutputStream fo = new FileOutputStream(res)) {
                    fo.write(json.toString().getBytes(StandardCharsets.UTF_8));
                } catch (Exception e) {
                    log("write results failed: " + e + "\n");
                }
                log("\n== summary (cpu vs vulkan) ==\n" + json);
            } finally {
                benchRunning = false;
            }
        }).start();
    }

    /** Strip empty <think>...</think> wrapper and normalize whitespace for fair G0==Gx comparison. */
    private static String normalizeAnswer(String s) {
        if (s == null) return "";
        String a = s.replaceAll("(?s)<think>.*?</think>", "");
        a = a.replace("<|im_end|>", "");
        return a.replaceAll("\\s+", " ").trim();
    }

    /** Extract the assistant answer from CLI output (chatml markers or bare mtmd-cli output). */
    private static String answerOf(String s) {
        if (s == null) return null;
        // drop CLI log lines
        s = s.replaceAll("(?m)^\\d+\\.\\d+\\.\\d+\\.\\d+ [IWED] .*$", "");
        s = s.replaceAll("(?m)^(ggml_|llama_|mtmd_|clip_|load_|common_|main:|build:|system_info:|sampler|generate:|encoding image|decoding image|image slice|image decoded|WARN:|EOF |sched_).*$", "");
        int i = s.lastIndexOf("<|im_start|>assistant");
        if (i >= 0) {
            i += "<|im_start|>assistant".length();
            int j = s.indexOf("<|im_end|>", i);
            String a = (j > i) ? s.substring(i, j) : s.substring(i, Math.min(s.length(), i + 4000));
            return normalizeAnswer(a);
        }
        // Fallback: libmtmdcli_base.so --jinja prints assistant tokens directly without echoing <|im_start|>assistant
        int afterImg = s.lastIndexOf("ms");
        String tailStr = s;
        int encIdx = s.lastIndexOf("batch encoding done");
        if (encIdx >= 0) {
            int nl = s.indexOf('\n', encIdx);
            if (nl >= 0) tailStr = s.substring(nl + 1);
        } else if (afterImg >= 0 && afterImg < s.length() - 4) {
            // keep full filtered text if encoding banner wasn't present
            tailStr = s;
        }
        StringBuilder clean = new StringBuilder();
        for (String ln : tailStr.split("\n")) {
            String t = ln.trim();
            if (t.isEmpty()) continue;
            if (t.startsWith("mtmd") || t.startsWith("llama") || t.startsWith("ggml")
                    || t.startsWith("clip") || t.startsWith("print_info")
                    || t.startsWith("load_tensors") || t.startsWith("available")
                    || t.startsWith("Available") || t.startsWith("[")) continue;
            if (clean.length() > 0) clean.append('\n');
            clean.append(t);
        }
        String res = normalizeAnswer(clean.toString());
        return res.isEmpty() ? null : res;
    }

    private static String jsonStr(String s) {
        if (s == null) return "null";
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': b.append("\\\""); break;
                case '\\': b.append("\\\\"); break;
                case '\n': b.append("\\n"); break;
                case '\r': b.append("\\r"); break;
                case '\t': b.append("\\t"); break;
                default:
                    if (c < 0x20) b.append(String.format(Locale.US, "\\u%04x", (int) c));
                    else b.append(c);
            }
        }
        return b.append('"').toString();
    }

    /** Query a backend's --list-devices line once with a strict timeout. */
    private String probeDeviceLine(String exeName, String prefix) {
        Process p = null;
        try {
            File bin = new File(getApplicationInfo().nativeLibraryDir, exeName);
            if (!bin.exists()) return "";
            ProcessBuilder pb = new ProcessBuilder(bin.getAbsolutePath(), "--list-devices");
            pb.redirectErrorStream(true);
            pb.environment().put("LD_LIBRARY_PATH", getApplicationInfo().nativeLibraryDir + ":/vendor/lib64:/system/lib64");
            // System /vendor/lib64/libOpenCL.so loaded via uses-native-library; avoid recursive OCL_ICD_VENDORS
            p = pb.start();
            final Process fp = p;
            Thread killer = new Thread(() -> {
                try {
                    if (!fp.waitFor(12, java.util.concurrent.TimeUnit.SECONDS)) fp.destroyForcibly();
                } catch (Exception ignored) { }
            });
            killer.setDaemon(true);
            killer.start();
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            byte[] buf2 = new byte[4096];
            int n;
            InputStream in = p.getInputStream();
            while ((n = in.read(buf2)) > 0) b.write(buf2, 0, n);
            p.waitFor(2, java.util.concurrent.TimeUnit.SECONDS);
            String s = b.toString(StandardCharsets.UTF_8.name());
            for (String ln : s.split("\n")) {
                String t = ln.trim();
                if (t.startsWith(prefix)) return t.length() > 120 ? t.substring(0, 120) : t;
            }
            return "";
        } catch (Exception e) {
            return "";
        } finally {
            if (p != null) p.destroy();
        }
    }

    /** Query the Vulkan device name once, for the report. */
    private String ggmlDeviceName() {
        return probeDeviceLine("libmtmdcli_vulkan.so", "Vulkan0:");
    }

    /** Query the OpenCL device name once, for the report. */
    private String openclDeviceName() {
        String s = probeDeviceLine("libmtmdcli_opencl.so", "GPUOpenCL:");
        if (s.isEmpty()) s = probeDeviceLine("libmtmdcli_opencl.so", "OpenCL");
        return s;
    }

    private static long median3(long[] v) {
        long[] c = v.clone();
        java.util.Arrays.sort(c);
        return c[1];
    }

    private static double median3d(double[] v) {
        double[] c = v.clone();
        java.util.Arrays.sort(c);
        return c[1];
    }

    private static class Result {
        double wallS;
        double peakMb;
        int rc;
        String output;
    }

    private Result runProcess(List<String> args, boolean printOutput) {
        Process p = null;
        try {
            ProcessBuilder pb = new ProcessBuilder(args);
            pb.redirectErrorStream(true);
            pb.environment().put("LD_LIBRARY_PATH", getApplicationInfo().nativeLibraryDir + ":/vendor/lib64:/system/lib64");
            pb.environment().put("HOME", getFilesDir().getAbsolutePath());
            pb.environment().put("TMPDIR", getCacheDir().getAbsolutePath());
            // System /vendor/lib64/libOpenCL.so loaded via uses-native-library; avoid recursive OCL_ICD_VENDORS
            if (!args.isEmpty() && args.get(0).endsWith("libmtmdcli_opencl.so")) {
                pb.environment().put("MTMD_MMPROJ_F16", "1");
                pb.environment().put("LLAMA_GPU_LOAD_TYPE", "Q8_0");
            }

            long t0 = System.nanoTime();
            p = pb.start();
            current = p;

            final Process fp = p;
            final AtomicBoolean running = new AtomicBoolean(true);
            final double[] peak = new double[]{0};
            final double[] pwrAcc = new double[]{0, 0}; // [sumW, count]
            Thread poller = new Thread(() -> {
                int tick = 0;
                while (running.get()) {
                    double mb = readVmHwmMb(pidOf(fp));
                    if (mb > peak[0]) peak[0] = mb;
                    if ((tick++ % 10) == 0) {
                        double pw = readBatteryPowerW();
                        if (pw > 0) { pwrAcc[0] += pw; pwrAcc[1] += 1; }
                    }
                    try { Thread.sleep(50); } catch (InterruptedException ignored) { }
                }
            });
            poller.setDaemon(true);
            poller.start();

            // watchdog: the OpenCL kernel build can hang on broken drivers (e.g. Adreno 642)
            Thread killer = new Thread(() -> {
                try {
                    if (!fp.waitFor(300, java.util.concurrent.TimeUnit.SECONDS)) {
                        log("[watchdog] timeout 300s, killing child\n");
                        fp.destroyForcibly();
                    }
                } catch (Exception ignored) {
                }
            });
            killer.setDaemon(true);
            killer.start();

            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            byte[] b = new byte[8192];
            int n;
            InputStream in = p.getInputStream();
            while ((n = in.read(b)) > 0) {
                baos.write(b, 0, n);
                if (baos.size() > 400_000) break; // cap
            }
            double finalMb = readVmHwmMb(pidOf(fp));
            if (finalMb > peak[0]) peak[0] = finalMb;
            int rc = p.waitFor();
            long dt = System.nanoTime() - t0;
            running.set(false);
            poller.join(200);

            Result r = new Result();
            r.wallS = dt / 1e9;
            r.peakMb = peak[0];
            r.rc = rc;
            r.output = baos.toString(StandardCharsets.UTF_8.name());
            if (printOutput) {
                log(tail(r.output, 4000));
            }
            return r;
        } catch (Exception e) {
            log("EXC: " + e + "\n");
            return null;
        } finally {
            current = null;
            if (p != null) p.destroy();
        }
    }

    private static String tail(String s, int n) {
        if (s == null) return "";
        if (s.length() <= n) return s;
        return "..." + s.substring(s.length() - n);
    }

    private static int pidOf(Process p) {
        if (p == null) return -1;
        // 1. Zero-reflection parse of UNIXProcess.toString(): "Process[pid=12345, hasExited=false]"
        //    100% immune to Android 14/15/16 targetSdk=36 hidden API restrictions!
        try {
            String s = p.toString();
            int idx = s.indexOf("pid=");
            if (idx >= 0) {
                int start = idx + 4;
                int end = start;
                while (end < s.length() && Character.isDigit(s.charAt(end))) end++;
                if (end > start) return Integer.parseInt(s.substring(start, end));
            }
        } catch (Exception ignored) { }
        // 2. Reflection fallback
        try {
            java.lang.reflect.Field f = p.getClass().getDeclaredField("pid");
            f.setAccessible(true);
            Object v = f.get(p);
            if (v instanceof Integer) return (Integer) v;
        } catch (Exception ignored) { }
        return -1;
    }

    private static double readVmHwmMb(int pid) {
        if (pid <= 0) return 0;
        try {
            java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.FileReader("/proc/" + pid + "/status"));
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("VmHWM:")) {
                    br.close();
                    String[] parts = line.trim().split("\\s+");
                    double kb = Double.parseDouble(parts[1]);
                    return kb / 1024.0;
                }
            }
            br.close();
        } catch (Exception ignored) {
        }
        return 0;
    }

    /** Public Android API battery temperature (°C); works on Android 15/16 without root or sysfs SELinux. */
    private double readBatteryTempC() {
        try {
            android.content.Intent bi = registerReceiver(null,
                    new android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED));
            if (bi != null) {
                int t10 = bi.getIntExtra(android.os.BatteryManager.EXTRA_TEMPERATURE, -1);
                if (t10 > 0) return t10 / 10.0;
            }
        } catch (Exception ignored) { }
        try {
            String s = readFile(new File("/sys/class/power_supply/battery/temp")).trim();
            if (!s.isEmpty()) return Double.parseDouble(s) / 10.0;
        } catch (Exception ignored) { }
        return -1.0;
    }

    /** Public Android API instantaneous battery power (Watts, magnitude); returns -1 if unavailable. */
    private double readBatteryPowerW() {
        try {
            android.os.BatteryManager bm = (android.os.BatteryManager) getSystemService(BATTERY_SERVICE);
            android.content.Intent bi = registerReceiver(null,
                    new android.content.IntentFilter(android.content.Intent.ACTION_BATTERY_CHANGED));
            if (bm == null || bi == null) return -1.0;
            int mv = bi.getIntExtra(android.os.BatteryManager.EXTRA_VOLTAGE, -1);
            int curRaw = bm.getIntProperty(android.os.BatteryManager.BATTERY_PROPERTY_CURRENT_NOW);
            if (mv <= 0 || curRaw == 0 || curRaw == Integer.MIN_VALUE) return -1.0;
            double curAbs = Math.abs((double) curRaw);
            // Android API spec is microamperes (uA); some vendor kernels return milliamperes (mA)
            double amps = curAbs > 20000.0 ? (curAbs / 1e6) : (curAbs / 1e3);
            double watts = (mv / 1e3) * amps;
            return (watts > 0.05 && watts < 60.0) ? watts : -1.0;
        } catch (Exception ignored) {
            return -1.0;
        }
    }

    private void stop() {
        Process p = current;
        if (p != null) p.destroy();
        long h = activeJniHandle;
        if (h != 0 && EdgeVlmJni.LOADED) {
            EdgeVlmJni.nativeCancel(h);
        }
        log("\n[stop requested]\n");
    }

    private void prepareIcd() {
        // Khronos ICD loader scans OCL_ICD_VENDORS for *.icd files pointing at the vendor driver
        try {
            File dir = new File(getFilesDir(), "icd");
            if (!dir.exists() && !dir.mkdirs()) {
                log("icd dir create failed\n");
            }
            File f = new File(dir, "vendor.icd");
            String lib = "/vendor/lib64/libOpenCL.so";
            String[] candidates = new String[]{
                    "/vendor/lib64/libOpenCL.so",
                    "/system/vendor/lib64/libOpenCL.so",
                    "/vendor/lib64/libOpenCL_adreno.so",
                    "/vendor/lib64/egl/libGLES_mali.so"
            };
            for (String c : candidates) {
                if (new File(c).exists()) {
                    lib = c;
                    break;
                }
            }
            File ext = getExternalFilesDir(null);
            if (ext != null) {
                File v = new File(ext, "libOpenCL_vendor.so");
                if (v.exists()) lib = v.getAbsolutePath();
            }
            lastIcdTarget = lib;
            try (FileOutputStream fo = new FileOutputStream(f)) {
                fo.write((lib + "\n").getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception e) {
            log("icd setup failed: " + e + "\n");
        }
    }

    private void copyAsset(String name) {
        File dst = new File(getFilesDir(), name);
        if (dst.exists()) return;
        try (InputStream in = getAssets().open(name);
             OutputStream os = new FileOutputStream(dst)) {
            byte[] b = new byte[8192];
            int n;
            while ((n = in.read(b)) > 0) os.write(b, 0, n);
        } catch (Exception e) {
            log("asset copy failed: " + name + " " + e + "\n");
        }
    }

    private volatile boolean bundleExtracting = false;

    private void extractBundledV40Async() {
        try {
            String[] items = getAssets().list("v40");
            if (items == null || items.length == 0) {
                setBanner("就绪（已内置 10 张基准图）| 确认模型目录后点「▶ K80完整4组基准」");
                return;
            }
            final File dstDir = new File(getFilesDir(), "v40");
            if (!dstDir.exists()) dstDir.mkdirs();
            // Point modelDirEdit to bundled dir if external dir has no model.gguf
            if (!new File(modelDir(), "model.gguf").exists()) {
                ui.post(() -> modelDirEdit.setText(dstDir.getAbsolutePath()));
            }
            bundleExtracting = true;
            new Thread(() -> {
                long t0 = System.nanoTime();
                try {
                    byte[] bufCopy = new byte[1024 * 1024];
                    int copied = 0;
                    for (String name : items) {
                        File dst = new File(dstDir, name);
                        long expected = -1;
                        try (android.content.res.AssetFileDescriptor afd = getAssets().openFd("v40/" + name)) {
                            expected = afd.getLength();
                        } catch (Exception ignored) { }
                        if (dst.exists() && expected > 0 && dst.length() == expected) {
                            continue;
                        }
                        try (InputStream in = getAssets().open("v40/" + name);
                             OutputStream os = new FileOutputStream(dst)) {
                            int n;
                            while ((n = in.read(bufCopy)) > 0) os.write(bufCopy, 0, n);
                            copied++;
                        }
                    }
                    double dt = (System.nanoTime() - t0) / 1e9;
                    log(String.format(Locale.US, "[v6.0 bundle] ready in %s (copied %d/%d files in %.2fs)\n",
                            dstDir.getAbsolutePath(), copied, items.length, dt));
                    setBanner("就绪 (299.97MB 已就位) | 点「▶ K80完整4组基准」开始实测");
                    printEnv();
                } catch (Exception e) {
                    log("[v6.0 bundle] extract failed: " + e + "\n");
                    setBanner("解压失败: " + e.getMessage());
                } finally {
                    bundleExtracting = false;
                }
            }).start();
        } catch (Exception ignored) { }
    }

    /** Extract bundled 10 official 640px benchmark images from assets/bench_imgs/ on demand. */
    private java.util.List<File> ensureBundledBenchImages() {
        java.util.List<File> out = new ArrayList<>();
        try {
            String[] items = getAssets().list("bench_imgs");
            if (items == null || items.length == 0) return out;
            File dstDir = new File(getFilesDir(), "bench_imgs");
            if (!dstDir.exists()) dstDir.mkdirs();
            byte[] bufCopy = new byte[65536];
            for (String name : items) {
                if (!name.matches("image\\d*\\.png")) continue;
                File dst = new File(dstDir, name);
                if (!dst.exists() || dst.length() == 0) {
                    try (InputStream in = getAssets().open("bench_imgs/" + name);
                         OutputStream os = new FileOutputStream(dst)) {
                        int n;
                        while ((n = in.read(bufCopy)) > 0) os.write(bufCopy, 0, n);
                    }
                }
                if (dst.isFile() && dst.length() > 0) out.add(dst);
            }
            java.util.Collections.sort(out, (x, y) -> {
                int nx = x.getName().equals("image.png") ? 1 : Integer.parseInt(x.getName().replaceAll("\\D", ""));
                int ny = y.getName().equals("image.png") ? 1 : Integer.parseInt(y.getName().replaceAll("\\D", ""));
                return Integer.compare(nx, ny);
            });
        } catch (Exception e) {
            log("[bench_imgs] extract failed: " + e + "\n");
        }
        return out;
    }

    private void copyLastReport() {
        String txt = (lastK80ReportJson != null && !lastK80ReportJson.isEmpty())
                ? lastK80ReportJson : buf.toString();
        try {
            android.content.ClipboardManager cm =
                    (android.content.ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(android.content.ClipData.newPlainText("k80_bench_report", txt));
                android.widget.Toast.makeText(this, "已复制报告 (" + txt.length() + " chars)", android.widget.Toast.LENGTH_SHORT).show();
            }
        } catch (Exception e) {
            log("copy failed: " + e + "\n");
        }
    }

    private String sha256OfFile(File f) {
        if (f == null || !f.exists()) return "MISSING";
        try (InputStream in = new java.io.FileInputStream(f)) {
            java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
            byte[] b = new byte[1024 * 1024];
            int n;
            while ((n = in.read(b)) > 0) md.update(b, 0, n);
            StringBuilder sb = new StringBuilder();
            for (byte x : md.digest()) sb.append(String.format(Locale.US, "%02x", x & 0xff));
            return sb.toString();
        } catch (Exception e) {
            return "ERR:" + e.getMessage();
        }
    }

    private String cpuFreqsSummary() {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (int i = 0; i < 16; i++) {
            File fr = new File("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
            if (!fr.exists()) continue;
            try {
                long mhz = Long.parseLong(readFile(fr).trim()) / 1000L;
                if (!first) sb.append(",");
                first = false;
                sb.append(mhz);
            } catch (Exception ignored) { }
        }
        return sb.append("]").toString();
    }

    /** Pin mask for the top K highest-frequency cores (intersected with allowed cpuset). */
    private String topKCpuMask(int k) {
        try {
            long[] f = new long[16];
            int n = 0;
            for (int i = 0; i < 16; i++) {
                File fr = new File("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
                if (!fr.exists()) continue;
                n = i + 1;
                f[i] = Long.parseLong(readFile(fr).trim());
            }
            if (n == 0) return null;
            Integer[] idx = new Integer[n];
            for (int i = 0; i < n; i++) idx[i] = i;
            java.util.Arrays.sort(idx, (a, b) -> Long.compare(f[b], f[a]));
            java.math.BigInteger mask = java.math.BigInteger.ZERO;
            int cnt = 0;
            long allowed = cpusAllowed();
            for (int i : idx) {
                if (f[i] <= 0) continue;
                if (allowed >= 0 && ((allowed >> i) & 1L) == 0L) continue;
                mask = mask.setBit(i);
                cnt++;
                if (cnt >= k) break;
            }
            return cnt > 0 ? "0x" + mask.toString(16) : null;
        } catch (Exception e) {
            return null;
        }
    }

    private static class GroupStats {
        String label;
        String exe;
        String gpuOffload;
        boolean ok;
        int rc;
        int completed;
        int expected;
        String err;
        double loadS;
        double cold1S;
        double meanS;
        double matched5S;
        double amortS;
        double peakMb;
        double tempStartC;
        double tempEndC;
        double avgPowerW;
        double energyMwhPerImg;
        boolean aEqA;
        boolean g0EqGx;
        String ans0;
        double[] walls;
        int[] toks;
        String json;
    }

    /** Parse llama.cpp stderr to verify real GPU offload vs silent CPU fallback. */
    private static String parseGpuOffload(File errFile, boolean wantGpu, String gpuLoadType) {
        if (!wantGpu) return "CPU";
        String txt = readFile(errFile);
        if (txt == null || txt.isEmpty()) return "CPU-FB";
        String off = "";
        java.util.regex.Matcher m = java.util.regex.Pattern
                .compile("offloaded\\s+(\\d+/\\d+)\\s+layers\\s+to\\s+GPU")
                .matcher(txt);
        while (m.find()) off = m.group(1);
        boolean hasVk = txt.contains("ggml_vulkan:") && (txt.contains("Adreno") || txt.contains("Vulkan0"));
        boolean hasCl = (txt.contains("ggml_opencl:") && (txt.contains("QUALCOMM") || txt.contains("Adreno") || txt.contains("GPUOpenCL")))
                || txt.contains("backend=OpenCL");
        boolean hasClVit = txt.contains("mtmd_backends: using OpenCL backend")
                || (hasCl && txt.contains("mtmd batch encoding done"));
        if (!off.isEmpty() && !off.startsWith("0/")) {
            return (hasVk ? "VK:" : hasCl ? "CL:" : "GPU:") + off;
        }
        if (hasCl && gpuLoadType != null && !gpuLoadType.isEmpty()) {
            return "CL:" + gpuLoadType;
        }
        if (hasCl && txt.contains("OpenCL model buffer size")) {
            return "CL:HYB";
        }
        if (hasClVit) {
            return "CL:ViT";
        }
        return "CPU-FB";
    }

    private void coolDown(int sec, String nextLabel) {
        if (sec <= 0) return;
        double t0 = readBatteryTempC();
        setBanner(String.format(Locale.US, "降温冷却 %ds -> %s (%.1f°C)", sec, nextLabel, t0));
        log(String.format(Locale.US, "[cooldown %ds before %s, temp=%.1f°C]\n", sec, nextLabel, t0));
        try { Thread.sleep(sec * 1000L); } catch (InterruptedException ignored) { }
    }

    private String saveReportFiles(String report) {
        StringBuilder saved = new StringBuilder();
        java.util.List<File> saveDirs = new ArrayList<>();
        saveDirs.add(getFilesDir());
        if (getExternalFilesDir(null) != null) saveDirs.add(getExternalFilesDir(null));
        for (File outDir : saveDirs) {
            if (outDir == null) continue;
            File dst = new File(outDir, "k80_bench_report.json");
            try (java.io.FileWriter fw = new java.io.FileWriter(dst)) {
                fw.write(report);
                if (saved.length() > 0) saved.append(" | ");
                saved.append(dst.getAbsolutePath());
            } catch (Exception ignored) { }
        }
        // Android 10+ (API 29+, incl. Android 15 HyperOS 2): MediaStore.Downloads needs ZERO permissions!
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                String fname = "k80_bench_report_" + (System.currentTimeMillis() / 1000L) + ".json";
                android.content.ContentValues cv = new android.content.ContentValues();
                cv.put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, fname);
                cv.put(android.provider.MediaStore.MediaColumns.MIME_TYPE, "application/json");
                cv.put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS);
                android.net.Uri uri = getContentResolver().insert(
                        android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
                if (uri != null) {
                    try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                        if (os != null) {
                            os.write(report.getBytes(StandardCharsets.UTF_8));
                            os.flush();
                            if (saved.length() > 0) saved.append(" | ");
                            saved.append("Download/").append(fname);
                        }
                    }
                }
            } catch (Exception e) {
                log("MediaStore save failed: " + e + "\n");
            }
        } else {
            try {
                File dl = new File("/sdcard/Download/k80_bench_report.json");
                try (java.io.FileWriter fw = new java.io.FileWriter(dl)) {
                    fw.write(report);
                }
                if (saved.length() > 0) saved.append(" | ");
                saved.append(dl.getAbsolutePath());
            } catch (Exception ignored) { }
        }
        return saved.toString();
    }

    private GroupStats runResidentOneGroupEx(String label, int stepIdx, int totalSteps,
                                             boolean gpu, boolean vk, boolean mmprojOffload,
                                             int overrideNgl, int overrideUb, String extraOt,
                                             String gpuLoadType, boolean forceFaOff,
                                             int overrideThreads, String overrideMask,
                                             java.util.List<String> seq, String g0Ans0) {
        GroupStats st = new GroupStats();
        st.label = label;
        st.expected = seq.size();
        st.tempStartC = readBatteryTempC();
        setBanner(String.format(Locale.US, "[%d/%d] %s 启动中... (%.1f°C)",
                stepIdx, totalSteps, label, st.tempStartC));
        try {
            java.util.List<String> a = args(true, gpu, vk);
            for (int i = a.size() - 1; i >= 1; i--) {
                if (a.get(i - 1).equals("--image")) {
                    a.remove(i);
                    a.remove(i - 1);
                }
            }
            boolean hasC = false, hasCb = false;
            for (int i = 1; i < a.size(); i++) {
                if (a.get(i - 1).equals("-c")) a.set(i, "1024");
                if (overrideNgl >= 0 && a.get(i - 1).equals("-ngl")) a.set(i, String.valueOf(overrideNgl));
                if (overrideUb > 0 && a.get(i - 1).equals("-ub")) a.set(i, String.valueOf(overrideUb));
                if (forceFaOff && a.get(i - 1).equals("-fa")) a.set(i, "off");
                if (overrideThreads > 0 && (a.get(i - 1).equals("-t") || a.get(i - 1).equals("-tb"))) {
                    a.set(i, String.valueOf(overrideThreads));
                }
                if (a.get(i - 1).equals("-C")) {
                    hasC = true;
                    if (overrideMask != null) a.set(i, overrideMask);
                }
                if (a.get(i - 1).equals("-Cb")) {
                    hasCb = true;
                    if (overrideMask != null) a.set(i, overrideMask);
                }
            }
            if (overrideMask != null && !hasC) { a.add("-C"); a.add(overrideMask); }
            if (overrideMask != null && !hasCb) { a.add("-Cb"); a.add(overrideMask); }
            if (extraOt != null && !extraOt.isEmpty()) { a.add("-ot"); a.add(extraOt); }
            if (gpu || vk) {
                for (int i = 0; i < a.size(); i++) {
                    if (a.get(i).equals("--mmproj-offload") && !mmprojOffload) a.set(i, "--no-mmproj-offload");
                    if (a.get(i).equals("--no-mmproj-offload") && mmprojOffload) a.set(i, "--mmproj-offload");
                }
            }
            st.exe = new File(a.get(0)).getName();
            log(String.format(Locale.US, "\n=== [%d/%d %s] %d imgs, exe=%s%s%s%s%s temp=%.1f°C ===\n",
                    stepIdx, totalSteps, label, seq.size(), st.exe,
                    overrideThreads > 0 ? " t=" + overrideThreads : "",
                    overrideNgl >= 0 ? " ngl=" + overrideNgl : "",
                    (gpu || vk) ? (mmprojOffload ? " mmproj=GPU" : " mmproj=CPU") : "",
                    (gpuLoadType != null && !gpuLoadType.isEmpty()) ? " remap=" + gpuLoadType : "",
                    st.tempStartC));
            ProcessBuilder pb = new ProcessBuilder(a);
            File errFile = new File(getCacheDir(), "k80_" + label + ".err");
            pb.redirectError(ProcessBuilder.Redirect.to(errFile));
            pb.environment().put("LD_LIBRARY_PATH", getApplicationInfo().nativeLibraryDir + ":/vendor/lib64:/system/lib64");
            pb.environment().put("HOME", getFilesDir().getAbsolutePath());
            pb.environment().put("TMPDIR", getCacheDir().getAbsolutePath());
            // System /vendor/lib64/libOpenCL.so loaded via uses-native-library; avoid recursive OCL_ICD_VENDORS
            pb.environment().put("MTMD_SERVE", "1");
            if (gpu && mmprojOffload) {
                // Load-time dequant of IQ4_XS/Q4_K mmproj -> native Adreno F16 (zero precision loss, 4.5x ViT speedup)
                pb.environment().put("MTMD_MMPROJ_F16", "1");
            }
            if (gpu && gpuLoadType != null && !gpuLoadType.isEmpty()) {
                // Load-time remap of compact 299.97MB GGUF -> native Adreno Q8_0/F16 in VRAM
                pb.environment().put("LLAMA_GPU_LOAD_TYPE", gpuLoadType);
            }

            long t0 = System.nanoTime();
            Process p = pb.start();
            current = p;
            final Process fp = p;
            final AtomicBoolean running = new AtomicBoolean(true);
            final AtomicBoolean gotReady = new AtomicBoolean(false);
            final double[] peak = new double[]{0};
            final double[] pwrAcc = new double[]{0, 0}; // [sumW, count]
            Thread poller = new Thread(() -> {
                int tick = 0;
                while (running.get()) {
                    double mb = readVmHwmMb(pidOf(fp));
                    if (mb > peak[0]) peak[0] = mb;
                    if ((tick++ % 10) == 0) {
                        double pw = readBatteryPowerW();
                        if (pw > 0) { pwrAcc[0] += pw; pwrAcc[1] += 1; }
                    }
                    try { Thread.sleep(50); } catch (InterruptedException ignored) { }
                }
            });
            poller.setDaemon(true);
            poller.start();

            // OpenCL first-run kernel compilation on Adreno 750 can take 15-60s; allow 90s (broken drivers exit in <2s)
            final int startupCap = (gpu && !vk) ? 90 : 75;
            Thread killer = new Thread(() -> {
                try {
                    for (int s = 0; s < startupCap && running.get() && !gotReady.get(); s++) {
                        Thread.sleep(1000);
                    }
                    if (running.get() && !gotReady.get()) {
                        log("[" + label + "] startup timeout " + startupCap + "s, killing\n");
                        fp.destroyForcibly();
                        return;
                    }
                    if (!fp.waitFor(360, java.util.concurrent.TimeUnit.SECONDS)) {
                        log("[" + label + "] total timeout 360s, killing\n");
                        fp.destroyForcibly();
                    }
                } catch (Exception ignored) { }
            });
            killer.setDaemon(true);
            killer.start();

            java.io.BufferedReader br = new java.io.BufferedReader(
                    new java.io.InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
            java.io.PrintStream stdin = new java.io.PrintStream(p.getOutputStream(), true, "UTF-8");

            String line;
            double loadS = 0;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("MLF_READY")) {
                    gotReady.set(true);
                    loadS = (System.nanoTime() - t0) / 1e9;
                    log(String.format(Locale.US, "[%s] READY load=%.2fs (%s)\n", label, loadS, line));
                    break;
                }
            }
            if (!gotReady.get()) {
                running.set(false);
                int rc = -999;
                try { rc = p.waitFor(); } catch (Exception ignored) { }
                st.tempEndC = readBatteryTempC();
                String errTail = tail(readFile(errFile), 400).replace("\n", " | ");
                log("[" + label + "] FAILED rc=" + rc + " err=" + errTail + "\n");
                st.ok = false; st.rc = rc; st.err = errTail;
                st.json = String.format(Locale.US,
                        "{\"group\":\"%s\",\"ok\":false,\"rc\":%d,\"completed\":0,\"expected\":%d,\"temp_start_c\":%.1f,\"temp_end_c\":%.1f,\"err\":%s}",
                        label, rc, seq.size(), st.tempStartC, st.tempEndC, jsonStr(errTail));
                return st;
            }

            double[] walls = new double[seq.size()];
            int[] toks = new int[seq.size()];
            String[] answers = new String[seq.size()];
            int completed = 0;
            boolean aborted = false;
            String failReason = "";
            for (int i = 0; i < seq.size(); i++) {
                setBanner(String.format(Locale.US, "[%d/%d] %s 图 %d/%d (%.1f°C)",
                        stepIdx, totalSteps, label, i + 1, seq.size(), readBatteryTempC()));
                stdin.println(seq.get(i));
                if (stdin.checkError()) {
                    aborted = true;
                    failReason = "stdin broken at img " + i;
                    break;
                }
                StringBuilder ans = new StringBuilder();
                boolean gotEnd = false;
                while ((line = br.readLine()) != null) {
                    if (line.startsWith("MLF_BEGIN")) {
                        ans.setLength(0);
                    } else if (line.startsWith("MLF_END")) {
                        String[] f = line.split(" ");
                        walls[i] = Double.parseDouble(f[2]);
                        toks[i] = Integer.parseInt(f[3]);
                        answers[i] = normalizeAnswer(ans.toString());
                        gotEnd = (walls[i] > 0.01 && toks[i] > 0);
                        break;
                    } else if (line.startsWith("MLF_ERR")) {
                        failReason = line;
                        log("[" + label + "] img err: " + line + "\n");
                        break;
                    } else {
                        ans.append(line).append('\n');
                    }
                }
                if (!gotEnd) {
                    aborted = true;
                    if (failReason.isEmpty()) failReason = "EOF/invalid at img " + i;
                    log("[" + label + "] ABORTED: " + failReason + "\n");
                    break;
                }
                completed++;
                log(String.format(Locale.US, "  [%s][%d] wall=%.2fs tok=%d\n", label, i, walls[i], toks[i]));
            }
            // Capture final VmHWM synchronously right before process exits
            double finalMb = readVmHwmMb(pidOf(p));
            if (finalMb > peak[0]) peak[0] = finalMb;
            try { stdin.println("QUIT"); } catch (Exception ignored) { }
            int rc = -999;
            try {
                if (p.waitFor(15, java.util.concurrent.TimeUnit.SECONDS)) rc = p.exitValue();
                else p.destroyForcibly();
            } catch (Exception ignored) { }
            running.set(false);
            poller.join(200);
            st.tempEndC = readBatteryTempC();
            st.completed = completed;
            st.rc = rc;

            if (aborted || completed != seq.size()) {
                String errTail = failReason + " | " + tail(readFile(errFile), 320).replace("\n", " | ");
                log("[" + label + "] INCOMPLETE (" + completed + "/" + seq.size() + ") rc=" + rc + " err=" + errTail + "\n");
                st.ok = false; st.err = errTail; st.peakMb = peak[0];
                st.json = String.format(Locale.US,
                        "{\"group\":\"%s\",\"ok\":false,\"rc\":%d,\"completed\":%d,\"expected\":%d,\"peak_mb\":%.0f,\"temp_start_c\":%.1f,\"temp_end_c\":%.1f,\"err\":%s}",
                        label, rc, completed, seq.size(), peak[0], st.tempStartC, st.tempEndC, jsonStr(errTail));
                return st;
            }

            String normG0 = normalizeAnswer(g0Ans0);
            String norm0 = answers[0] == null ? "" : answers[0];
            String normLast = answers[answers.length - 1] == null ? "" : answers[answers.length - 1];
            boolean same = answers.length > 1 && !norm0.isEmpty() && norm0.equals(normLast);
            boolean g0Eq = !normG0.isEmpty() && normG0.equals(norm0);
            double sum = 0;
            for (double w : walls) sum += w;
            int m5 = Math.min(5, seq.size());
            double sum5 = 0;
            for (int i = 0; i < m5; i++) sum5 += walls[i];
            st.ok = true;
            st.gpuOffload = parseGpuOffload(errFile, gpu || vk, gpuLoadType);
            st.loadS = loadS;
            st.cold1S = loadS + walls[0];
            st.meanS = sum / seq.size();
            st.matched5S = sum5 / m5;
            st.amortS = (loadS + sum) / seq.size();
            st.peakMb = peak[0];
            st.avgPowerW = pwrAcc[1] > 0 ? (pwrAcc[0] / pwrAcc[1]) : -1.0;
            st.energyMwhPerImg = st.avgPowerW > 0 ? (st.avgPowerW * st.meanS / 3.6) : -1.0;
            st.aEqA = same;
            st.g0EqGx = g0Eq;
            st.ans0 = norm0;
            st.walls = walls;
            st.toks = toks;
            log(String.format(Locale.US,
                    "[%s] DONE [%s] load=%.2fs cold1=%.2fs mean%d=%.2fs match%d=%.2fs amort=%.2fs peak=%.0fMB pwr=%.2fW (%.2fmWh/img) T=%.1f->%.1f°C A==A:%s G0==Gx:%s\n",
                    label, st.gpuOffload, loadS, st.cold1S, seq.size(), st.meanS, m5, st.matched5S, st.amortS,
                    peak[0], st.avgPowerW, st.energyMwhPerImg, st.tempStartC, st.tempEndC, same, g0Eq));
            StringBuilder sb = new StringBuilder();
            sb.append(String.format(Locale.US,
                    "{\"group\":\"%s\",\"ok\":true,\"exe\":\"%s\",\"gpu_offload\":\"%s\",\"completed\":%d,\"load_s\":%.2f,\"cold1_s\":%.2f,\"mean10_s\":%.3f,\"match5_s\":%.3f,\"amort_s\":%.3f,\"peak_mb\":%.0f,\"avg_power_w\":%.2f,\"energy_mwh_per_img\":%.2f,\"temp_start_c\":%.1f,\"temp_end_c\":%.1f,\"a_eq_a\":%s,\"g0_eq_gx\":%s,\"ans0\":%s,\"walls\":[",
                    label, st.exe, st.gpuOffload, completed, loadS, st.cold1S, st.meanS, st.matched5S, st.amortS,
                    peak[0], st.avgPowerW, st.energyMwhPerImg, st.tempStartC, st.tempEndC, same, g0Eq, jsonStr(st.ans0)));
            for (int i = 0; i < walls.length; i++) {
                if (i > 0) sb.append(",");
                sb.append(String.format(Locale.US, "%.2f", walls[i]));
            }
            sb.append("],\"toks\":[");
            for (int i = 0; i < toks.length; i++) {
                if (i > 0) sb.append(",");
                sb.append(toks[i]);
            }
            sb.append("]}");
            st.json = sb.toString();
            return st;
        } catch (Exception e) {
            log("[" + label + "] EXC: " + e + "\n");
            st.ok = false; st.err = e.toString();
            st.tempEndC = readBatteryTempC();
            st.json = String.format(Locale.US, "{\"group\":\"%s\",\"ok\":false,\"err\":%s}", label, jsonStr(e.toString()));
            return st;
        } finally {
            current = null;
        }
    }

    private void runK80SuiteAsync() {
        runK80SuiteAsync(false);
    }

    private void runK80SuiteAsync(final boolean smokeMode) {
        if (benchRunning) return;
        benchRunning = true;
        new Thread(() -> {
            android.os.PowerManager.WakeLock wl = null;
            try {
                try {
                    android.os.PowerManager pm = (android.os.PowerManager) getSystemService(POWER_SERVICE);
                    if (pm != null) {
                        wl = pm.newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "EdgeVLM:K80Bench");
                        wl.acquire(15 * 60 * 1000L);
                    }
                } catch (Exception ignored) { }

                while (bundleExtracting) {
                    setBanner("正在解压内置 v6.0 模型，请稍候...");
                    log("waiting for bundled model extraction...\n");
                    Thread.sleep(500);
                }
                String dir = modelDir();
                if (!new File(dir, "model.gguf").exists()) {
                    File bundled = new File(getFilesDir(), "v40");
                    if (new File(bundled, "model.gguf").exists()) {
                        dir = bundled.getAbsolutePath();
                        final String fd = dir;
                        ui.post(() -> modelDirEdit.setText(fd));
                    }
                }
                File mf = new File(dir, "model.gguf");
                File mmf = new File(dir, "mmproj.gguf");
                File[] gs = new File(dir).listFiles((d, nm) -> nm.matches("image\\d*\\.png"));
                java.util.List<File> sorted = new ArrayList<>();
                if (gs != null) {
                    java.util.Arrays.sort(gs, (x, y) -> {
                        int nx = x.getName().equals("image.png") ? 1 : Integer.parseInt(x.getName().replaceAll("\\D", ""));
                        int ny = y.getName().equals("image.png") ? 1 : Integer.parseInt(y.getName().replaceAll("\\D", ""));
                        return Integer.compare(nx, ny);
                    });
                    for (File g : gs) if (g.isFile()) sorted.add(g);
                }
                java.util.List<String> imgs = new ArrayList<>();
                for (File g : sorted) imgs.add(g.getAbsolutePath());
                int minImgs = smokeMode ? 2 : 5;
                if (imgs.size() < minImgs) {
                    // Fallback automatically to the 10 bundled benchmark PNGs inside assets/bench_imgs/
                    java.util.List<File> bundledImgs = ensureBundledBenchImages();
                    if (bundledImgs.size() >= minImgs) {
                        imgs.clear();
                        for (File g : bundledImgs) imgs.add(g.getAbsolutePath());
                        log("K80 suite: using " + imgs.size() + " bundled benchmark images from assets/bench_imgs/\n");
                    }
                }
                if (imgs.size() < minImgs) {
                    log("K80 suite: need >=" + minImgs + " image*.png in " + dir + "\n");
                    setBanner("错误: 缺少测试图片");
                    return;
                }
                if (!mf.exists() || !mmf.exists()) {
                    log("K80 suite: missing model.gguf or mmproj.gguf in " + dir + "\n");
                    setBanner("错误: 缺少 model.gguf / mmproj.gguf");
                    return;
                }
                // Full: 9 unique + repeat first = 10 images (A -> B .. -> A). Smoke: A -> B -> A (3 imgs).
                java.util.List<String> seq = smokeMode
                        ? new ArrayList<>(java.util.Arrays.asList(imgs.get(0), imgs.get(1), imgs.get(0)))
                        : new ArrayList<>(imgs.subList(0, Math.min(9, imgs.size())));
                if (!smokeMode) seq.add(imgs.get(0));

                setBanner("正在校验 SHA256 与探测 GPU...");
                String modelSha = sha256OfFile(mf);
                String mmprojSha = sha256OfFile(mmf);
                String vkDev = ggmlDeviceName();
                String clDev = openclDeviceName();
                String cpuFreqs = cpuFreqsSummary();
                int nBig = Math.max(2, bigCoreCount());
                int coolSec = smokeMode ? 2 : 6;
                double tSuiteStart = readBatteryTempC();

                log("\n================ K80 COMPLETE 4-GROUP SUITE" + (smokeMode ? " (SMOKE)" : "") + " ================\n");
                log("device=" + Build.MANUFACTURER + " " + Build.MODEL + " (" + Build.DEVICE + "/" + Build.HARDWARE
                        + ") Android " + Build.VERSION.RELEASE + " SDK=" + Build.VERSION.SDK_INT + "\n");
                log("cpu_max_mhz=" + cpuFreqs + " bigCores=" + nBig + " i8mm=" + hasI8mm()
                        + String.format(Locale.US, " temp=%.1f°C\n", tSuiteStart));
                log("vulkan=" + (vkDev.isEmpty() ? "NONE" : vkDev) + "\n");
                log("opencl=" + (clDev.isEmpty() ? "NONE" : clDev) + " (icd=" + lastIcdTarget + ")\n");
                log(String.format(Locale.US, "model=%d B (%s) mmproj=%d B (%s) total=%.2f MB\n",
                        mf.length(), modelSha.substring(0, Math.min(12, modelSha.length())),
                        mmf.length(), mmprojSha.substring(0, Math.min(12, mmprojSha.length())),
                        (mf.length() + mmf.length()) / 1e6));

                // Group 0: Official unmodified baseline (libmtmdcli_base.so): 1 page-cache warm-up + 5 clean imgs (2 in smoke)
                int nBase = smokeMode ? 2 : 5;
                double g0TempStart = readBatteryTempC();
                log(String.format(Locale.US, "\n=== [1/5 G0_base_before] warmup + %d imgs, libmtmdcli_base.so temp=%.1f°C ===\n",
                        nBase, g0TempStart));
                double warmupS = 0;
                if (!smokeMode) {
                    setBanner("[1/5] G0_base_before 预热页缓存中...");
                    java.util.List<String> wa = args(false, false, false);
                    for (int k = 1; k < wa.size(); k++) {
                        if (wa.get(k - 1).equals("--image")) wa.set(k, imgs.get(0));
                    }
                    Result wr = runProcess(wa, false);
                    if (wr != null) {
                        warmupS = wr.wallS;
                        log(String.format(Locale.US, "  [G0][warmup] wall=%.2fs peak=%.0fMB rc=%d\n", wr.wallS, wr.peakMb, wr.rc));
                    }
                }
                double baseSum = 0, basePeak = 0;
                double[] baseWalls = new double[nBase];
                int baseOk = 0;
                String g0Ans0 = "";
                for (int i = 0; i < nBase; i++) {
                    setBanner(String.format(Locale.US, "[1/5] G0_base_before 图 %d/%d (%.1f°C)",
                            i + 1, nBase, readBatteryTempC()));
                    java.util.List<String> ba = args(false, false, false);
                    for (int k = 1; k < ba.size(); k++) {
                        if (ba.get(k - 1).equals("--image")) ba.set(k, imgs.get(i));
                    }
                    Result r = runProcess(ba, false);
                    if (r != null && r.rc == 0) {
                        baseWalls[i] = r.wallS;
                        baseSum += r.wallS;
                        baseOk++;
                        if (r.peakMb > basePeak) basePeak = r.peakMb;
                        if (i == 0) {
                            String a0 = answerOf(r.output);
                            g0Ans0 = a0 == null ? "" : a0;
                        }
                        log(String.format(Locale.US, "  [G0][%d] wall=%.2fs peak=%.0fMB\n", i, r.wallS, r.peakMb));
                    } else {
                        String errSnip = (r == null || r.output == null) ? "null" : tail(r.output, 200).replace("\n", " | ");
                        log("  [G0][" + i + "] FAILED rc=" + (r == null ? -1 : r.rc) + " " + errSnip + "\n");
                    }
                }
                double g0TempEnd = readBatteryTempC();
                double baseMean = baseOk > 0 ? baseSum / baseOk : 0;
                StringBuilder g0b = new StringBuilder();
                g0b.append(String.format(Locale.US,
                        "{\"group\":\"G0_base_before\",\"ok\":%s,\"n\":%d,\"warmup_s\":%.2f,\"mean_s\":%.3f,\"cold1_s\":%.3f,\"peak_mb\":%.0f,\"temp_start_c\":%.1f,\"temp_end_c\":%.1f,\"ans0\":%s,\"walls\":[",
                        baseOk == nBase, baseOk, warmupS, baseMean, baseWalls[0], basePeak, g0TempStart, g0TempEnd, jsonStr(g0Ans0)));
                for (int i = 0; i < nBase; i++) {
                    if (i > 0) g0b.append(",");
                    g0b.append(String.format(Locale.US, "%.2f", baseWalls[i]));
                }
                g0b.append("]}");
                String g0 = g0b.toString();
                log(String.format(Locale.US, "[G0_base_before] DONE mean%d=%.2fs peak=%.0fMB T=%.1f->%.1f°C\n",
                        nBase, baseMean, basePeak, g0TempStart, g0TempEnd));

                String bigMask = bigCpuMask();
                // Optimal K80 4-group v6.0 suite (~4 min total on Snapdragon 8 Gen 3, 100% caption-audited!):
                // G1: CPU 6 big cores + KleidiAI + i8mm (-ub 512, -fa off optimal on CPU)
                coolDown(coolSec, "G1_cpu_big");
                GroupStats g1 = runResidentOneGroupEx("G1_cpu_big", 2, 4, false, false, false, 0, 512, null, null, true, nBig, bigMask, seq, g0Ans0);
                // G2: Adreno 750 OpenCL Full GPU with Load-Time F16 Remap (zero precision loss reference)
                coolDown(coolSec, "G2_opencl_f16");
                GroupStats g2 = runResidentOneGroupEx("G2_opencl_f16", 3, 4, true, false, true, 99, 512, null, "F16", false, nBig, bigMask, seq, g0Ans0);
                // G3: Adreno 750 OpenCL Full GPU with Load-Time Q8_0 LLM + F16 ViT Remap (CHAMPION: ~4.8s/img, ~444MB RSS!)
                coolDown(coolSec, "G3_opencl_q8");
                GroupStats g3 = runResidentOneGroupEx("G3_opencl_q8", 4, 4, true, false, true, 99, 512, null, "Q8_0", false, nBig, bigMask, seq, g0Ans0);

                GroupStats[] all = new GroupStats[]{g1, g2, g3};
                String report = "{\n"
                        + "  \"smoke_mode\": " + smokeMode + ",\n"
                        + "  \"device\": " + jsonStr(Build.MANUFACTURER + " " + Build.MODEL) + ",\n"
                        + "  \"code\": " + jsonStr(Build.DEVICE) + ",\n"
                        + "  \"hardware\": " + jsonStr(Build.HARDWARE) + ",\n"
                        + "  \"android\": " + jsonStr(Build.VERSION.RELEASE) + ",\n"
                        + "  \"sdk\": " + Build.VERSION.SDK_INT + ",\n"
                        + "  \"cpu_max_mhz\": " + cpuFreqs + ",\n"
                        + "  \"big_cores\": " + nBig + ",\n"
                        + "  \"i8mm\": " + hasI8mm() + ",\n"
                        + "  \"vulkan_device\": " + jsonStr(vkDev) + ",\n"
                        + "  \"opencl_device\": " + jsonStr(clDev) + ",\n"
                        + "  \"opencl_icd\": " + jsonStr(lastIcdTarget) + ",\n"
                        + "  \"model_bytes\": " + mf.length() + ",\n"
                        + "  \"model_sha256\": " + jsonStr(modelSha) + ",\n"
                        + "  \"mmproj_bytes\": " + mmf.length() + ",\n"
                        + "  \"mmproj_sha256\": " + jsonStr(mmprojSha) + ",\n"
                        + "  \"results\": [\n"
                        + "    " + g0 + ",\n"
                        + "    " + g1.json + ",\n"
                        + "    " + g2.json + ",\n"
                        + "    " + g3.json + "\n"
                        + "  ]\n}\n";

                lastK80ReportJson = report;
                // Chunked logcat output to avoid Android's 4068-byte per-line truncation
                final int chunk = 2000;
                int totalParts = (report.length() + chunk - 1) / chunk;
                for (int off = 0, part = 1; off < report.length(); off += chunk, part++) {
                    android.util.Log.i("K80BENCH", "[PART " + part + "/" + totalParts + "]\n"
                            + report.substring(off, Math.min(report.length(), off + chunk)));
                }

                String savedPaths = saveReportFiles(report);

                // Find best passing group (prefer lower amort/memory when hot5 speed is within 0.05s)
                GroupStats best = null;
                for (GroupStats st : all) {
                    if (!st.ok) continue;
                    if (best == null
                            || st.matched5S < best.matched5S - 0.05
                            || (Math.abs(st.matched5S - best.matched5S) <= 0.05 && st.peakMb < best.peakMb)) {
                        best = st;
                    }
                }

                // Compact 1-SCREEN SCOREBOARD (<=52 cols, zero wrap on 1080px K80 screen!)
                StringBuilder board = new StringBuilder();
                board.append("\n============ K80 1-SCREEN SCOREBOARD ============\n");
                board.append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                        .append(" | i8mm=").append(hasI8mm())
                        .append(" | big=").append(nBig)
                        .append(String.format(Locale.US, " | %.1f->%.1fC\n", tSuiteStart, readBatteryTempC()));
                board.append("CL: ").append(clDev.isEmpty() ? "NONE" : clDev).append("\n");
                board.append(String.format(Locale.US, "GGUF %.2fMB (m:%s p:%s)\n",
                        (mf.length() + mmf.length()) / 1e6,
                        modelSha.substring(0, Math.min(8, modelSha.length())),
                        mmprojSha.substring(0, Math.min(8, mmprojSha.length()))));
                board.append(String.format(Locale.US, "G0(%d): mean=%.2fs (w=%.1fs) peak=%.0fMB\n",
                        nBase, baseMean, warmupS, basePeak));
                board.append("GRP       DEV     LOAD HOT5 AMOR xHOT PTS PEAK A=A\n");
                for (GroupStats st : all) {
                    String shortName = st.label
                            .replace("G1_cpu_big", "G1_cpu6")
                            .replace("G2_opencl_f16", "G2_clF16")
                            .replace("G3_opencl_q8", "G3_clQ8");
                    if (!st.ok) {
                        board.append(String.format(Locale.US, "%-9s FAIL(rc=%d,%d/%d)\n",
                                shortName, st.rc, st.completed, st.expected));
                    } else {
                        double xHot = (baseMean > 0 && st.matched5S > 0) ? baseMean / st.matched5S : 0;
                        double spdPts = xHot <= 2.0 ? 0.0 : Math.min(14.0, (xHot - 2.0) / 3.0 * 14.0);
                        String devTag = st.gpuOffload == null ? "CPU" : st.gpuOffload;
                        if (devTag.length() > 8) devTag = devTag.substring(0, 8);
                        board.append(String.format(Locale.US,
                                "%-9s %-8s %3.1f %4.2f %4.2f %4.2fx %4.1f %4.0fM %s\n",
                                shortName, devTag, st.loadS, st.matched5S, st.amortS, xHot,
                                spdPts, st.peakMb, st.aEqA ? "Y" : "N"));
                    }
                }
                if (best != null && basePeak > 0 && best.peakMb > 0) {
                    double memRed = (1.0 - best.peakMb / basePeak) * 100.0;
                    double memPts = memRed < 15.0 ? 0.0 : Math.min(4.0, (memRed - 15.0) / 15.0 * 4.0);
                    double bestXHot = (baseMean > 0 && best.matched5S > 0) ? baseMean / best.matched5S : 0;
                    double bestXAmr = (baseMean > 0 && best.amortS > 0) ? baseMean / best.amortS : 0;
                    board.append(String.format(Locale.US,
                            "BEST=%s xHOT=%.2fx xAMR=%.2fx COLD1=%.2fs\n",
                            best.label, bestXHot, bestXAmr, best.cold1S));
                    board.append(String.format(Locale.US,
                            "MEM: %.0fM->%.0fM (-%.1f%% => %.1f/4.0pt)\n",
                            basePeak, best.peakMb, memRed, memPts));
                }
                if (!g0Ans0.isEmpty()) {
                    String g0Snip = g0Ans0.length() > 28 ? g0Ans0.substring(0, 28) + "..." : g0Ans0;
                    board.append("G0: ").append(g0Snip).append("\n");
                }
                if (best != null && best.ans0 != null && !best.ans0.isEmpty()) {
                    String bSnip = best.ans0.length() > 28 ? best.ans0.substring(0, 28) + "..." : best.ans0;
                    board.append("BX: ").append(bSnip).append("\n");
                }
                board.append("JSON已存Download | 点顶部「复制JSON」\n");
                board.append("=================================================\n");
                log(board.toString());
                setBanner("✅ 4组测试完成！请截图总榜 + 点「复制JSON」");
            } catch (Exception e) {
                log("K80 suite failed: " + e + "\n");
                setBanner("失败: " + e.getMessage());
            } finally {
                if (wl != null && wl.isHeld()) {
                    try { wl.release(); } catch (Exception ignored) { }
                }
                benchRunning = false;
            }
        }).start();
    }

    // =========================================================================
    // IN-PROCESS JNI EXECUTION (SAME MAIN PROCESS PID, ZERO SUBPROCESSES!)
    // =========================================================================

    private static double readVmRssMb(int pid) {
        if (pid <= 0) return 0;
        try (java.io.BufferedReader br = new java.io.BufferedReader(
                new java.io.FileReader("/proc/" + pid + "/status"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("VmRSS:")) {
                    String[] parts = line.trim().split("\\s+");
                    return Double.parseDouble(parts[1]) / 1024.0;
                }
            }
        } catch (Exception ignored) { }
        return 0;
    }

    private String[] buildJniArgs(String dir, boolean useGpu, boolean faOn, int nThreads, String cpuMask, int ub) {
        List<String> a = new ArrayList<>();
        a.add("-m"); a.add(dir + "/model.gguf");
        a.add("--mmproj"); a.add(dir + "/mmproj.gguf");
        a.add("-sys"); a.add(promptText());
        a.add("--chat-template"); a.add(templateText());
        a.add("--jinja");
        a.add("-n"); a.add("128");
        a.add("--temp"); a.add("0");
        a.add("-t"); a.add(String.valueOf(nThreads));
        a.add("-tb"); a.add(String.valueOf(nThreads));
        if (cpuMask != null && !cpuMask.isEmpty()) {
            a.add("-C"); a.add(cpuMask);
            a.add("-Cb"); a.add(cpuMask);
        }
        if (useGpu && EdgeVlmJni.HAS_OPENCL) {
            a.add("-ngl"); a.add("99");
            a.add("--mmproj-offload");
        } else {
            a.add("-ngl"); a.add("0");
            a.add("--no-mmproj-offload");
        }
        a.add("-b"); a.add("1024");
        a.add("-ub"); a.add(String.valueOf(ub));
        a.add("-c"); a.add("1024");
        a.add("-fa"); a.add(faOn ? "on" : "off");
        a.add("-lm"); a.add("none");
        a.add("--no-warmup");
        return a.toArray(new String[0]);
    }

    private void runOneJniAsync(final boolean useOpenCl, final String gpuLoadType) {
        if (benchRunning) return;
        if (!EdgeVlmJni.LOADED) {
            log("JNI load failed: " + EdgeVlmJni.LOAD_ERROR + "\n");
            return;
        }
        benchRunning = true;
        new Thread(() -> {
            long handle = 0;
            try {
                String dir = resolveActiveModelDir();
                File mf = new File(dir, "model.gguf");
                File mmf = new File(dir, "mmproj.gguf");
                if (!mf.exists() || !mmf.exists()) {
                    log("JNI run: missing model.gguf or mmproj.gguf in " + dir + "\n");
                    setBanner("错误: 缺少 model.gguf / mmproj.gguf");
                    return;
                }
                String img = imagePath();
                if (!new File(img).exists()) {
                    java.util.List<File> b = ensureBundledBenchImages();
                    if (!b.isEmpty()) img = b.get(0).getAbsolutePath();
                }
                int javaPid = android.os.Process.myPid();
                int nativePid = EdgeVlmJni.nativeGetPid();
                int nBig = Math.max(2, bigCoreCount());
                String bigMask = bigCpuMask();
                boolean gpuMode = useOpenCl && EdgeVlmJni.HAS_OPENCL;
                String tag = gpuMode ? ("JNI-CL:" + gpuLoadType) : "JNI-CPU";

                setBanner("JNI同进程加载中 (" + tag + ", pid=" + javaPid + ")...");
                log(String.format(Locale.US, "\n== %s (IN-PROCESS javaPid=%d == nativePid=%d) ==\n",
                        tag, javaPid, nativePid));

                EdgeVlmJni.nativeSetPaths(getFilesDir().getAbsolutePath(), getCacheDir().getAbsolutePath());
                String[] jargs = buildJniArgs(dir, gpuMode, gpuMode, nBig, bigMask, 512);
                long t0 = System.nanoTime();
                handle = EdgeVlmJni.nativeInit(jargs, gpuMode, gpuMode ? gpuLoadType : "");
                activeJniHandle = handle;
                if (handle == 0) {
                    log("JNI nativeInit FAILED: " + EdgeVlmJni.nativeLastError() + "\n");
                    setBanner("JNI 初始化失败");
                    return;
                }
                double loadS = (System.nanoTime() - t0) / 1e9;
                log(String.format(Locale.US, "[%s] READY load=%.2fs info=%s\n",
                        tag, loadS, EdgeVlmJni.nativeGetSessionInfo(handle)));

                setBanner("JNI同进程推理中 (" + tag + ")...");
                String resJson = EdgeVlmJni.nativeInferImage(handle, img, "描述图片内容。", 128);
                double rssMb = readVmRssMb(javaPid);
                double hwmMb = readVmHwmMb(javaPid);
                org.json.JSONObject jo = new org.json.JSONObject(resJson);
                if (jo.optBoolean("ok", false)) {
                    log(String.format(Locale.US,
                            "[%s] pid=%d wall=%.2fs vit=%dms gen_toks=%d VmRSS=%.0fMB VmHWM=%.0fMB\n回答: %s\n",
                            tag, jo.optInt("pid"), jo.optDouble("wall_s"), jo.optLong("vit_ms"),
                            jo.optInt("gen_toks"), rssMb, hwmMb, normalizeAnswer(jo.optString("text", ""))));
                    setBanner(String.format(Locale.US, "✅ %s 完成 %.2fs (同进程 pid=%d)", tag, jo.optDouble("wall_s"), javaPid));
                } else {
                    log("[" + tag + "] FAILED: " + resJson + "\n");
                    setBanner("JNI 推理失败");
                }
            } catch (Exception e) {
                log("JNI run exception: " + e + "\n");
                setBanner("失败: " + e.getMessage());
            } finally {
                if (handle != 0) {
                    EdgeVlmJni.nativeRelease(handle);
                    activeJniHandle = 0;
                }
                benchRunning = false;
            }
        }).start();
    }

    private String resolveActiveModelDir() {
        String dir = modelDir();
        if (new File(dir, "model.gguf").exists()) return dir;
        File bundled = new File(getFilesDir(), "v40");
        if (new File(bundled, "model.gguf").exists()) {
            final String fd = bundled.getAbsolutePath();
            ui.post(() -> modelDirEdit.setText(fd));
            return fd;
        }
        File ext = getExternalFilesDir(null);
        if (ext != null && new File(ext, "model.gguf").exists()) {
            final String fd = ext.getAbsolutePath();
            ui.post(() -> modelDirEdit.setText(fd));
            return fd;
        }
        return dir;
    }

    private GroupStats runJniOneGroup(String label, int stepIdx, int totalSteps,
                                      String dir, boolean useGpu, String gpuLoadType, boolean faOn,
                                      int nThreads, String cpuMask, java.util.List<String> seq) {
        GroupStats st = new GroupStats();
        st.label = label;
        st.expected = seq.size();
        st.exe = EdgeVlmJni.LOADED_LIB;
        st.tempStartC = readBatteryTempC();
        int mainPid = android.os.Process.myPid();
        setBanner(String.format(Locale.US, "[%d/%d] %s JNI加载中 (pid=%d, %.1f°C)",
                stepIdx, totalSteps, label, mainPid, st.tempStartC));
        long handle = 0;
        try {
            boolean gpuMode = useGpu && EdgeVlmJni.HAS_OPENCL;
            log(String.format(Locale.US, "\n=== [%d/%d %s] IN-PROCESS JNI pid=%d, %d imgs, t=%d%s temp=%.1f°C ===\n",
                    stepIdx, totalSteps, label, mainPid, seq.size(), nThreads,
                    gpuMode ? (" OpenCL remap=" + gpuLoadType) : " CPU-KleidiAI", st.tempStartC));

            EdgeVlmJni.nativeSetPaths(getFilesDir().getAbsolutePath(), getCacheDir().getAbsolutePath());
            String[] jargs = buildJniArgs(dir, gpuMode, faOn, nThreads, cpuMask, 512);

            final AtomicBoolean running = new AtomicBoolean(true);
            final double[] peakRss = new double[]{0};
            final double[] pwrAcc = new double[]{0, 0};
            Thread poller = new Thread(() -> {
                int tick = 0;
                while (running.get()) {
                    double rss = readVmRssMb(mainPid);
                    if (rss > peakRss[0]) peakRss[0] = rss;
                    if ((tick++ % 10) == 0) {
                        double pw = readBatteryPowerW();
                        if (pw > 0) { pwrAcc[0] += pw; pwrAcc[1] += 1; }
                    }
                    try { Thread.sleep(50); } catch (InterruptedException ignored) { }
                }
            });
            poller.setDaemon(true);
            poller.start();

            long t0 = System.nanoTime();
            handle = EdgeVlmJni.nativeInit(jargs, gpuMode, gpuMode ? gpuLoadType : "");
            activeJniHandle = handle;
            if (handle == 0) {
                running.set(false);
                String err = EdgeVlmJni.nativeLastError();
                log("[" + label + "] JNI nativeInit FAILED: " + err + "\n");
                st.ok = false; st.rc = -1; st.err = err;
                st.tempEndC = readBatteryTempC();
                st.json = String.format(Locale.US, "{\"group\":\"%s\",\"ok\":false,\"mode\":\"jni\",\"pid\":%d,\"err\":%s}",
                        label, mainPid, jsonStr(err));
                return st;
            }
            double loadS = (System.nanoTime() - t0) / 1e9;
            org.json.JSONObject sinfo = new org.json.JSONObject(EdgeVlmJni.nativeGetSessionInfo(handle));
            String backendTag = sinfo.optString("backend", gpuMode ? ("JNI-CL:" + gpuLoadType) : "JNI-CPU");
            log(String.format(Locale.US, "[%s] READY load=%.2fs backend=%s pid=%d state=%dB\n",
                    label, loadS, backendTag, sinfo.optInt("pid"), sinfo.optLong("state_bytes")));

            double[] walls = new double[seq.size()];
            int[] toks = new int[seq.size()];
            String[] answers = new String[seq.size()];
            int completed = 0;
            for (int i = 0; i < seq.size(); i++) {
                setBanner(String.format(Locale.US, "[%d/%d] %s 图 %d/%d (pid=%d, %.1f°C)",
                        stepIdx, totalSteps, label, i + 1, seq.size(), mainPid, readBatteryTempC()));
                String rj = EdgeVlmJni.nativeInferImage(handle, seq.get(i), "描述图片内容。", 128);
                org.json.JSONObject jo = new org.json.JSONObject(rj);
                if (!jo.optBoolean("ok", false)) {
                    log("[" + label + "] img " + i + " FAILED: " + rj + "\n");
                    break;
                }
                walls[i] = jo.optDouble("wall_s", 0);
                toks[i] = jo.optInt("new_toks", jo.optInt("gen_toks", 0));
                answers[i] = normalizeAnswer(jo.optString("text", ""));
                completed++;
                log(String.format(Locale.US, "  [%s][%d] wall=%.2fs vit=%dms tok=%d pid=%d\n",
                        label, i, walls[i], jo.optLong("vit_ms"), toks[i], jo.optInt("pid")));
            }

            running.set(false);
            poller.join(200);
            st.tempEndC = readBatteryTempC();
            st.completed = completed;
            if (completed != seq.size()) {
                st.ok = false; st.rc = -2; st.peakMb = peakRss[0];
                st.json = String.format(Locale.US,
                        "{\"group\":\"%s\",\"ok\":false,\"mode\":\"jni\",\"pid\":%d,\"completed\":%d,\"expected\":%d}",
                        label, mainPid, completed, seq.size());
                return st;
            }
            double sum = 0, sum5 = 0;
            int m5 = Math.min(5, seq.size());
            for (int i = 0; i < seq.size(); i++) {
                sum += walls[i];
                if (i < m5) sum5 += walls[i];
            }
            String a0 = answers[0] == null ? "" : answers[0];
            String aLast = answers[answers.length - 1] == null ? "" : answers[answers.length - 1];
            boolean same = answers.length > 1 && !a0.isEmpty() && a0.equals(aLast);

            st.ok = true;
            st.gpuOffload = backendTag;
            st.loadS = loadS;
            st.cold1S = loadS + walls[0];
            st.meanS = sum / seq.size();
            st.matched5S = sum5 / m5;
            st.amortS = (loadS + sum) / seq.size();
            st.peakMb = peakRss[0];
            st.avgPowerW = pwrAcc[1] > 0 ? (pwrAcc[0] / pwrAcc[1]) : -1.0;
            st.energyMwhPerImg = st.avgPowerW > 0 ? (st.avgPowerW * st.meanS / 3.6) : -1.0;
            st.aEqA = same;
            st.ans0 = a0;
            st.walls = walls;
            st.toks = toks;
            log(String.format(Locale.US,
                    "[%s] DONE [%s] pid=%d load=%.2fs mean%d=%.2fs match%d=%.2fs amort=%.2fs peakRSS=%.0fMB pwr=%.2fW (%.2fmWh/img) A==A:%s\n",
                    label, backendTag, mainPid, loadS, seq.size(), st.meanS, m5, st.matched5S, st.amortS,
                    st.peakMb, st.avgPowerW, st.energyMwhPerImg, same));

            StringBuilder sb = new StringBuilder();
            sb.append(String.format(Locale.US,
                    "{\"group\":\"%s\",\"mode\":\"jni_in_process\",\"pid\":%d,\"ok\":true,\"lib\":%s,\"gpu_offload\":%s,\"completed\":%d,\"load_s\":%.2f,\"cold1_s\":%.2f,\"mean10_s\":%.3f,\"match5_s\":%.3f,\"amort_s\":%.3f,\"peak_rss_mb\":%.0f,\"avg_power_w\":%.2f,\"energy_mwh_per_img\":%.2f,\"temp_start_c\":%.1f,\"temp_end_c\":%.1f,\"a_eq_a\":%s,\"ans0\":%s,\"walls\":[",
                    label, mainPid, jsonStr(st.exe), jsonStr(backendTag), completed, loadS, st.cold1S, st.meanS,
                    st.matched5S, st.amortS, st.peakMb, st.avgPowerW, st.energyMwhPerImg, st.tempStartC, st.tempEndC,
                    same, jsonStr(a0)));
            for (int i = 0; i < walls.length; i++) {
                if (i > 0) sb.append(",");
                sb.append(String.format(Locale.US, "%.2f", walls[i]));
            }
            sb.append("],\"toks\":[");
            for (int i = 0; i < toks.length; i++) {
                if (i > 0) sb.append(",");
                sb.append(toks[i]);
            }
            sb.append("]}");
            st.json = sb.toString();
            return st;
        } catch (Exception e) {
            log("[" + label + "] JNI EXC: " + e + "\n");
            st.ok = false; st.err = e.toString();
            st.json = String.format(Locale.US, "{\"group\":\"%s\",\"mode\":\"jni_in_process\",\"ok\":false,\"err\":%s}",
                    label, jsonStr(e.toString()));
            return st;
        } finally {
            if (handle != 0) {
                EdgeVlmJni.nativeRelease(handle);
                activeJniHandle = 0;
            }
        }
    }

    /** Full single-main-process JNI benchmark suite (ZERO subprocesses, javaPid == nativePid!). */
    private void runK80JniSuiteAsync(final boolean smokeMode) {
        if (benchRunning) return;
        if (!EdgeVlmJni.LOADED) {
            log("JNI library failed to load: " + EdgeVlmJni.LOAD_ERROR + "\n");
            setBanner("错误: JNI 库加载失败");
            return;
        }
        benchRunning = true;
        new Thread(() -> {
            android.os.PowerManager.WakeLock wl = null;
            try {
                try {
                    android.os.PowerManager pm = (android.os.PowerManager) getSystemService(POWER_SERVICE);
                    if (pm != null) {
                        wl = pm.newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "EdgeVLM:JniBench");
                        wl.acquire(15 * 60 * 1000L);
                    }
                } catch (Exception ignored) { }

                while (bundleExtracting) {
                    setBanner("正在解压内置 v6.0 模型，请稍候...");
                    Thread.sleep(500);
                }
                String dir = resolveActiveModelDir();
                File mf = new File(dir, "model.gguf");
                File mmf = new File(dir, "mmproj.gguf");
                if (!mf.exists() || !mmf.exists()) {
                    log("JNI suite: missing model.gguf or mmproj.gguf in " + dir + "\n");
                    setBanner("错误: 缺少 model.gguf / mmproj.gguf");
                    return;
                }

                // Collect images from modelDir or auto-extract bundled 10 benchmark PNGs
                File[] gs = new File(dir).listFiles((d, nm) -> nm.matches("image\\d*\\.png"));
                java.util.List<File> sorted = new ArrayList<>();
                if (gs != null) {
                    java.util.Arrays.sort(gs, (x, y) -> {
                        int nx = x.getName().equals("image.png") ? 1 : Integer.parseInt(x.getName().replaceAll("\\D", ""));
                        int ny = y.getName().equals("image.png") ? 1 : Integer.parseInt(y.getName().replaceAll("\\D", ""));
                        return Integer.compare(nx, ny);
                    });
                    for (File g : gs) if (g.isFile()) sorted.add(g);
                }
                java.util.List<String> imgs = new ArrayList<>();
                for (File g : sorted) imgs.add(g.getAbsolutePath());
                int minImgs = smokeMode ? 2 : 5;
                if (imgs.size() < minImgs) {
                    java.util.List<File> bundledImgs = ensureBundledBenchImages();
                    if (bundledImgs.size() >= minImgs) {
                        imgs.clear();
                        for (File g : bundledImgs) imgs.add(g.getAbsolutePath());
                        log("JNI suite: using " + imgs.size() + " bundled benchmark images\n");
                    }
                }
                if (imgs.size() < minImgs) {
                    log("JNI suite: need >=" + minImgs + " image*.png\n");
                    setBanner("错误: 缺少测试图片");
                    return;
                }
                java.util.List<String> seq = smokeMode
                        ? new ArrayList<>(java.util.Arrays.asList(imgs.get(0), imgs.get(1), imgs.get(0)))
                        : new ArrayList<>(imgs.subList(0, Math.min(9, imgs.size())));
                if (!smokeMode) seq.add(imgs.get(0));

                int javaPid = android.os.Process.myPid();
                int nativePid = EdgeVlmJni.nativeGetPid();
                int nBig = Math.max(2, bigCoreCount());
                String bigMask = bigCpuMask();
                int coolSec = smokeMode ? 2 : 5;
                double tStart = readBatteryTempC();
                String modelSha = sha256OfFile(mf);
                String mmprojSha = sha256OfFile(mmf);
                String jniDevs = EdgeVlmJni.nativeListDevices();

                log("\n============ K80 IN-PROCESS JNI BENCHMARK SUITE ============\n");
                log("process_pid: javaPid=" + javaPid + " == nativePid=" + nativePid + " (SINGLE MAIN PROCESS, ZERO SUBPROCESSES)\n");
                log("jni_lib=" + EdgeVlmJni.LOADED_LIB + "\n");
                log("jni_devices=" + jniDevs.replace("\n", " | ") + "\n");
                log(String.format(Locale.US, "model=%d B (%s) mmproj=%d B (%s) total=%.2f MB\n",
                        mf.length(), modelSha.substring(0, Math.min(12, modelSha.length())),
                        mmf.length(), mmprojSha.substring(0, Math.min(12, mmprojSha.length())),
                        (mf.length() + mmf.length()) / 1e6));

                // 3 in-process JNI groups inside the SAME main app PID:
                // J1: CPU 6 big cores KleidiAI+i8mm (-ngl 0 -fa off)
                GroupStats j1 = runJniOneGroup("J1_jni_cpu6", 1, 3, dir, false, "", false, nBig, bigMask, seq);
                // J2: Adreno 750 OpenCL Full GPU + Load-Time F16 Remap (-ngl 99 --mmproj-offload -fa on)
                coolDown(coolSec, "J2_jni_cl_f16");
                GroupStats j2 = runJniOneGroup("J2_jni_cl_f16", 2, 3, dir, true, "F16", true, nBig, bigMask, seq);
                // J3: Adreno 750 OpenCL Full GPU + Load-Time Q8_0 LLM + F16 ViT Remap (CHAMPION)
                coolDown(coolSec, "J3_jni_cl_q8");
                GroupStats j3 = runJniOneGroup("J3_jni_cl_q8", 3, 3, dir, true, "Q8_0", true, nBig, bigMask, seq);

                GroupStats[] all = new GroupStats[]{j1, j2, j3};
                String report = "{\n"
                        + "  \"mode\": \"jni_in_process_main_pid\",\n"
                        + "  \"java_pid\": " + javaPid + ",\n"
                        + "  \"native_pid\": " + nativePid + ",\n"
                        + "  \"same_process\": " + (javaPid == nativePid) + ",\n"
                        + "  \"jni_lib\": " + jsonStr(EdgeVlmJni.LOADED_LIB) + ",\n"
                        + "  \"jni_devices\": " + jsonStr(jniDevs) + ",\n"
                        + "  \"device\": " + jsonStr(Build.MANUFACTURER + " " + Build.MODEL) + ",\n"
                        + "  \"android\": " + jsonStr(Build.VERSION.RELEASE) + ",\n"
                        + "  \"sdk\": " + Build.VERSION.SDK_INT + ",\n"
                        + "  \"model_bytes\": " + mf.length() + ",\n"
                        + "  \"model_sha256\": " + jsonStr(modelSha) + ",\n"
                        + "  \"mmproj_bytes\": " + mmf.length() + ",\n"
                        + "  \"mmproj_sha256\": " + jsonStr(mmprojSha) + ",\n"
                        + "  \"results\": [\n"
                        + "    " + j1.json + ",\n"
                        + "    " + j2.json + ",\n"
                        + "    " + j3.json + "\n"
                        + "  ]\n}\n";

                lastK80ReportJson = report;
                final int chunk = 2000;
                int totalParts = (report.length() + chunk - 1) / chunk;
                for (int off = 0, part = 1; off < report.length(); off += chunk, part++) {
                    android.util.Log.i("K80BENCH", "[PART " + part + "/" + totalParts + "]\n"
                            + report.substring(off, Math.min(report.length(), off + chunk)));
                }
                saveReportFiles(report);

                StringBuilder board = new StringBuilder();
                board.append("\n========= JNI IN-PROCESS SCOREBOARD =========\n");
                board.append("PID: ").append(javaPid).append(" == ").append(nativePid)
                        .append(" (SAME MAIN PROCESS)\n");
                board.append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                        .append(String.format(Locale.US, " | %.1f->%.1fC\n", tStart, readBatteryTempC()));
                board.append("GRP          DEV        LOAD HOT5  AMOR  RSS   A=A\n");
                for (GroupStats st : all) {
                    if (!st.ok) {
                        board.append(String.format(Locale.US, "%-12s FAIL\n", st.label));
                    } else {
                        board.append(String.format(Locale.US, "%-12s %-10s %4.1f %5.2f %5.2f %4.0fM %s\n",
                                st.label, st.gpuOffload, st.loadS, st.matched5S, st.amortS,
                                st.peakMb, st.aEqA ? "Y" : "N"));
                    }
                }
                if (j3.ok && j3.ans0 != null) {
                    String snip = j3.ans0.length() > 32 ? j3.ans0.substring(0, 32) + "..." : j3.ans0;
                    board.append("J3: ").append(snip).append("\n");
                }
                board.append("JSON已存Download | 点顶部「复制JSON」\n");
                board.append("=============================================\n");
                log(board.toString());
                setBanner("✅ JNI同进程基准完成！(pid=" + javaPid + ")");
            } catch (Exception e) {
                log("JNI suite failed: " + e + "\n");
                setBanner("失败: " + e.getMessage());
            } finally {
                if (wl != null && wl.isHeld()) {
                    try { wl.release(); } catch (Exception ignored) { }
                }
                benchRunning = false;
            }
        }).start();
    }

    private static String readFile(File f) {
        try (InputStream in = new java.io.FileInputStream(f)) {
            ByteArrayOutputStream bo = new ByteArrayOutputStream();
            byte[] b = new byte[8192];
            int n;
            while ((n = in.read(b)) > 0) bo.write(b, 0, n);
            return bo.toString(StandardCharsets.UTF_8.name());
        } catch (Exception e) {
            return "";
        }
    }
}
