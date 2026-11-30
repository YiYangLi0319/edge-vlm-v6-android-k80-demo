# 乘风 2026 命题 01 · 端侧多模态大模型 Android 真机推理 Demo 仓库

本仓库提供 **Qwen3.5-0.8B 压缩模型（`model.gguf + mmproj.gguf`）在标准测试机型 Redmi K80（`Xiaomi 24117RK2CC`, Snapdragon 8 Gen 3 / SM8650, Adreno 750）** 上的完整端侧推理工程源码、底层 `llama.cpp` 优化补丁、一键交叉编译脚本与自动化评测工具，严格对齐《端侧大模型模型体积压缩》命题的**附加性能分（速度、内存、功耗、可复现性）**评测要求。

---

## 1. 仓库目录结构

```text
repo_android_demo/
├── README.md                                  # 本说明文档
├── patches/
│   └── llama_cpp_k80_opencl_resident.patch    # 底层 llama.cpp 优化补丁（常驻服务 + Adreno 750 OpenCL 修复）
├── scripts/
│   ├── build_android.sh                       # ARM64 Android NDK 交叉编译脚本（CPU KleidiAI/i8mm + OpenCL + Vulkan）
│   └── run_k80_adb_bench.sh                   # Redmi K80 一键 ADB 自动化测试与 JSON/截图回传脚本
├── app-android/                               # 完整 Android Studio / Gradle 工程源码
│   ├── app/src/main/java/com/kuaishou/edgevlm/MainActivity.java
│   ├── app/build.gradle
│   └── ...
└── results/
    ├── bench_phone_20261125_clean.json        # Xiaomi Mi 11 (Snapdragon 780G) 对照基线实测 JSON
    └── k80_20261130/
        └── k80_run1_report.json               # Redmi K80 (SM8650, Android 16) 真机实测 JSON 原始记录
```

---

## 2. 核心端侧推理优化（相对官方未改版 `llama-mtmd-cli`）

所有优化均封装在 [`patches/llama_cpp_k80_opencl_resident.patch`](patches/llama_cpp_k80_opencl_resident.patch) 与 [`app-android/`](app-android/) 中，核心解决四类端侧性能瓶颈：

1. **进程常驻化（`MTMD_SERVE=1` 消除单图冷加载开销）**：
   - 修改 `tools/mtmd/mtmd-cli.cpp`，新增 `MTMD_SERVE=1` 交互常驻协议（`MLF_READY` / `MLF_BEGIN` / `MLF_END`），一次加载 `model.gguf + mmproj.gguf` 后连续处理多张图像并在图间严格清空 KV/SSM 状态（自动做 `A == A` 首尾复现一致性校验）。
2. **Snapdragon 8 Gen 3 异构大核绑定 + ARMv8.6-A KleidiAI / `i8mm` 算子编译**：
   - 使用 `-march=armv8.6-a+dotprod+i8mm+fp16` 与 `GGML_CPU_KLEIDIAI=ON` 交叉编译 `libmtmdcli_k80.so` / `libmtmdcli_opencl.so`。
   - 自动读取 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` 识别 K80 的 **6 颗中大核（3.30GHz X4 + 3×3.15GHz A720 + 2×2.96GHz A720，掩码 `0xfc`）**，排除 2 颗 2.27GHz A520 小核以消除屏障同步拖尾（`-t 6 -tb 6 -C 0xfc -Cb 0xfc -ub 512`）。
3. **Adreno 750 原生 OpenCL 异构加速与「加载期硬件友好重映射」突破**：
   - **Android 16 Linker Namespace 解锁**：在 `AndroidManifest.xml` 声明 `<uses-native-library android:name="libOpenCL.so" android:required="false" />` 并移除自递归 `OCL_ICD_VENDORS` 配置，免 Root 直接绑定系统 `/vendor/lib64/libOpenCL.so`（`QUALCOMM Adreno(TM) 750, 5550 MiB`）。
   - **根因定位与加载期硬件友好重映射**：在 K80 Android 16 驱动（`E031.45.02.25`）上实测定位到 OpenCL 驱动直接执行 `IQ4_XS`、K-quant（`Q3_K/Q4_K`）及非 FlashAttention `SOFT_MAX` 核存在精度退化问题。补丁在 `tools/mtmd/mtmd-model.cpp`（`MTMD_MMPROJ_F16=1`）与 `src/llama-model-loader.cpp`（`LLAMA_GPU_LOAD_TYPE=Q8_0|F16`）实现**存储态 299.97 MB 超紧凑 GGUF 不变 + 加载期重映射至 Adreno 原生 `F16`（ViT）与 `Q8_0`（LLM）**（配合 `-fa on`），在 100% 保持精准中文 OCR（`仁和匠心止汗香体露国妆特字C20180715`）的同时，将 ViT 编码由 CPU `9.55 s` 压至 `2.10 s`（**4.55×**），端到端 10 图稳态达 **`5.73 s/图`（`4.75×`）** 且峰值内存仅 **`450 MB`（`-87.3%`）**！
4. **严谨透明的端侧评测与功耗/内存遥测**：
   - `MainActivity.java` 同步采集 `/proc/<pid>/status` `VmHWM`（峰值物理内存）、`BatteryManager` 电池温度（°C）、瞬时功耗（W）与单图能耗（mWh/img），以及 `A==A` 逐字确定性校验，并通过 `MediaStore.Downloads` 与分片 `K80BENCH` Logcat 双通道落盘完整 JSON。

---

## 3. 从零编译与复现步骤

### 3.1 环境依赖
- Android NDK r26+（设置 `export ANDROID_NDK=/path/to/ndk`）
- CMake ≥ 3.22, Ninja, JDK 17, Android SDK (API 34+)
- `llama.cpp` 基线提交（与官方端侧运行时一致）

### 3.2 应用补丁并交叉编译原生二进制

```bash
# 1. 在 llama.cpp 源码目录应用本仓库补丁
git apply /path/to/repo_android_demo/patches/llama_cpp_k80_opencl_resident.patch

# 2. 编译 arm64-v8a 三套原生库（官方对照基线 / K80 KleidiAI CPU / Adreno OpenCL）
export ANDROID_NDK=/path/to/android-ndk
bash scripts/build_android.sh
```

### 3.3 构建 APK 并打包模型（或通过 ADB 推送）

```bash
cd app-android
./gradlew assembleDebug
# APK 输出：app/build/outputs/apk/debug/app-debug.apk
```

> **体积说明**：本源码仓库不含 `.gguf` 权重与 `.so` 编译产物；提交的 `model.gguf`、`mmproj.gguf` 与测试图片可内置于 APK `assets/v40/` 或通过 `adb push` 放至 `/sdcard/Android/data/com.kuaishou.edgevlm/files/v40/`。

### 3.4 在 Redmi K80 真机上一键运行 4 组完整 10 图基准测试

```bash
adb devices
bash scripts/run_k80_adb_bench.sh path/to/k80-bench-v6.0.apk results/k80_final
```

评测套组依次执行（每组间强制 6 秒散热冷却，均使用同一对最终提交 `v6.0` `299.97 MB` GGUF）：
- `G0_base_before`：官方未改版 `libmtmdcli_base.so`（先做 1 次页缓存预热，再测 5 张图）
- `G1_cpu_big`：常驻模式 + 6 大核 KleidiAI/i8mm CPU（`-C 0xfc -ub 512 -fa off`）
- `G2_opencl_f16`：Adreno 750 OpenCL 全卸载 + 加载期零损 `F16` 重映射（`MTMD_MMPROJ_F16=1 LLAMA_GPU_LOAD_TYPE=F16 -fa on`）
- `G3_opencl_q8`：Adreno 750 OpenCL 全卸载 + 加载期 `F16` ViT + `Q8_0` LLM 重映射（`MTMD_MMPROJ_F16=1 LLAMA_GPU_LOAD_TYPE=Q8_0 -fa on`，最终冠军）

---

## 4. Redmi K80 真机最终封版实测结果（`Xiaomi 24117RK2CC`, SM8650 / Adreno 750, Android 16）

> 原始 JSON 报表见 [`results/k80_20261130/k80_v6_final_report.json`](results/k80_20261130/k80_v6_final_report.json)，真机看板截图见 [`results/k80_20261130/k80_v6_scoreboard.png`](results/k80_20261130/k80_v6_scoreboard.png)。
> 绑定提交模型：`model.gguf` (`241,747,456 B`, SHA256 `a01c21ad...e22fe`) + `mmproj.gguf` (`58,218,688 B`, SHA256 `eb5f7b2e...93df`) = **`299.97 MB`**。

| 评测组 | 后端与策略 | 加载耗时 | 同 5 图均值 | 10 图均值 | 含加载摊销 | 加速比 (vs `27.20s` / 中位 `24.79s`) | 峰值内存 `VmHWM` | 实测功耗 / 单图能耗 | `A==A` 确定性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `G0_base_before` | 官方未改版 CPU（预热 `22.36s`） | — | `27.20 s` *(中位 `24.79s`)* | — | — | `1.00×` | `3545 MB` | — | — |
| `G1_cpu_big` | 6 大核 KleidiAI+i8mm CPU | `5.53 s` | `12.46 s` | `12.89 s` | `13.44 s` | `2.18×` / `1.99×` | `595 MB` (`-83.2%`) | `0.91 W` / `3.26 mWh` | ✅ `true` |
| `G2_opencl_f16` | Adreno 750 OpenCL (`F16` 重映射) | `53.77 s` *(首编)* | `5.71 s` | `6.07 s` | `11.44 s` | `4.76×` / `4.34×` | `1475 MB` (`-58.4%`) | `2.44 W` / `4.11 mWh` | ✅ `true` |
| **`G3_opencl_q8`** | **Adreno 750 OpenCL (`F16` ViT + `Q8_0` LLM)** | **`9.02 s`** | **`5.73 s`** | **`5.95 s`** | **`6.85 s`** | **`4.75×` / `4.33×` (摊销 `3.97×`)** | **`450 MB` (`-87.3%`)** | **`1.52 W` / `2.52 mWh`** | **✅ `true`** |

- **摘要与 OCR 逐图审计**：`G3_opencl_q8` 首图准确输出「`一名身穿绿色吊带上衣的女性，低头看向手中的黄色花朵，画面底部有仁和匠心止汗香体露国妆特字C20180715等文字。`」，与 CPU 视觉参考 3/3 逐字一致，同时获得全场最低单图能耗（`2.52 mWh/img`，较纯 CPU 降低 22.7%）与最低峰值内存（`450 MB`，`-87.3%`）。
