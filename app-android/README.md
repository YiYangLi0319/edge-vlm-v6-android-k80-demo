# EdgeVLM Android Demo（推理加速附加题交付物）

一个可编译、可安装的 Android Demo App，用于复现「推理链路优化前后」的端到端耗时与峰值内存差异。
模型推理由 `llama.cpp` 的 `llama-mtmd-cli` 完成，App 以独立进程方式调用它，因此测量口径与
命令行基准完全一致（每次推理一个进程，包含模型加载）。

## 目录

```
app-android/
├── app/
│   ├── build.gradle
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── assets/            # 固定测试图 + 系统提示词 + chat template
│       ├── java/com/kuaishou/edgevlm/MainActivity.java
│       └── jniLibs/arm64-v8a/
│           ├── libmtmdcli.so  # 静态链接的 llama-mtmd-cli（重命名以便随 APK 解压）
│           └── libomp.so      # NDK OpenMP 运行库
├── gradle/wrapper/            # Gradle 8.13
├── build.gradle / settings.gradle / local.properties
└── README.md
```

## 构建

依赖：JDK 17+、Android SDK（compileSdk 36）、NDK 28（仅重新生成二进制时需要）。

```bash
export JAVA_HOME=/path/to/jdk-17-or-21
export ANDROID_HOME=/path/to/Android/sdk
./gradlew assembleDebug
# 产物：app/build/outputs/apk/debug/app-debug.apk
```

> 若公司网络无法访问 `dl.google.com`，`settings.gradle` 已内置阿里云 Maven 镜像。

## 安装与模型放置

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

模型默认放在 `/data/local/tmp/edge-vlm-mobile/v34/`（`model.gguf` + `mmproj.gguf`），
也可以在 App 顶部的输入框改成其它目录（例如
`/sdcard/Android/data/com.kuaishou.edgevlm/files/`）。

```bash
adb push model.gguf   /data/local/tmp/edge-vlm-mobile/v34/
adb push mmproj.gguf  /data/local/tmp/edge-vlm-mobile/v34/
```

固定测试图、系统提示词与 chat template 已打进 `assets/`，首次启动自动复制到 App 私有目录。

## 运行

App 内按钮：

- **环境检查**：确认 model / mmproj / 图片 / 可执行文件是否就位。
- **单次(优化前)** / **单次(优化后)**：各跑一次，显示墙钟、峰值 RSS 与模型输出。
- **3+3 基准**：交替各跑 3 次，取中位数，写出 `files/bench_results.json`。

也可以完全用 adb 触发（无需点屏幕）：

```bash
adb shell am start -n com.kuaishou.edgevlm/.MainActivity --ez run true  --ez after true
adb shell am start -n com.kuaishou.edgevlm/.MainActivity --ez bench true
adb logcat -s EdgeVLMDemo   # 实时结果
```

结果文件：

```bash
adb shell run-as com.kuaishou.edgevlm cat files/bench_results.json
```

## 两组配置

| | 优化前 | 优化后 |
|---|---|---|
| 构建 | 原始 llama.cpp | 带 ARMv8.2 dotprod 指令集 |
| 线程 | `-t 4 -tb 4` | `-t 4 -tb 6` |
| ubatch | 512 | 256 |
| ctx | 默认 262144 | 2048 |
| Flash Attention | 默认 | on |
| 加载 | mmap | `-lm none` + `--no-warmup` |

## 重新生成原生二进制

```bash
NDK=$ANDROID_HOME/ndk/28.2.13676358
cmake -S llama.cpp -B build-arm64 -G "Unix Makefiles" \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF
cmake --build build-arm64 --target llama-mtmd-cli -j8
$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip --strip-all \
  build-arm64/bin/llama-mtmd-cli
cp build-arm64/bin/llama-mtmd-cli app/src/main/jniLibs/arm64-v8a/libmtmdcli.so
```

红米 K80（骁龙 8 Gen 3）上可把 `-DGGML_OPENCL=ON` 编出 GPU 版本，用 `-ngl` 指定 offload 层数，
重复上面的 before/after 测量即可。

## 诚实边界

- 当前二进制是 CPU-only；小米 11 青春版（本机测试机）的 OpenCL/Vulkan 后端均崩溃，无法验证 GPU 路径。
- 官方指定机型是红米 K80，本工程在 K80 上应能直接运行，但性能数字需在 K80 上重测。
- 冷启动不计入官方口径，本工程测量的是稳态单次推理（含进程内模型加载）。

## 已验证（Android 14 arm64 模拟器，API 34）

- 安装：`adb install -r app-debug.apk` ✅
- 以 App 进程调用 CLI，从 App 外部目录读取 340MB 模型 ✅
- 单次「优化后」推理：**wall 8.10 s，峰值 RSS 496 MB，rc=0**，输出正确 ✅
- 触发方式：`am start -n com.kuaishou.edgevlm/.MainActivity --es model_dir <dir> --ez run true --ez after true`

> 注意：`adb push` 到 `/sdcard/Android/data/<pkg>/files/` 后，需要
> `chmod 755` 目录、`chmod 644` 文件，否则 App UID 读不到（shell 创建的目录默认 0770）。
>
> 「3+3 基准」的 before 组需要默认 ctx 262144，峰值约 3.5GB；
> 模拟器 RAM < 4GB 时 before 组会失败，请在小内存模拟器上只跑单次或提高 `-memory`。

## 双二进制（2026-11-24 修正）

`perf/` 里的 1.41× 是「原始构建 → dotprod 构建」的差异。为让 App 复现同一口径，
现在打包了两套可执行文件：

| 组 | 可执行文件 | 来源 |
|---|---|---|
| 优化前 | `libmtmdcli_base.so` + `libllama*.so` / `libggml*.so` / `libmtmd.so` / `libc++_shared.so` | 设备上原始构建（2026-11-03） |
| 优化后 | `libmtmdcli.so`（静态链接） | NDK 交叉编译，`armv8.2-a+dotprod` |

测试图优先读 `<model_dir>/image.png`（官方 113.png），否则用 assets 里的副本。

### 基准模式

- `--ez bench true`：before/after 各 3 次（需要 ≥8GB 可用内存，before 组峰值约 3.5GB）
- `--ez bench_after true`：只跑 after 3 次（7GB 机器上 before 组会触发 cgroup 回收、明显变慢）
- `--ez run true --ez after true|false`：单次

> 实测注意：在 7GB 的小米 11 上，before 组（默认 ctx 262144）会占用约 3.6GB，
> 叠加 App 进程与系统后触发内存回收/swap，单次可能拖到 1–3 分钟；
> 这不是推理变慢，而是系统在换页。K80（12GB）不受此影响。

## 最终双二进制结果（2026-11-24）

| 设备 | before | after | 加速 | 内存 |
|---|---|---|---|---|
| 小米 11 青春版（7GB） | 30.72 s / 3580 MB | 22.59 s / 505 MB | **1.36×** | **−85.9%** |
| Android 14 arm64 模拟器（6GB） | 7.88 s / 3584 MB | 6.93 s / 508 MB | 1.14× | −85.8% |

与 `perf/results.json` 的 9 对中位 **1.41× / −85.6%** 一致（真机热状态差异导致 1.36–1.41）。
按官方规则：速度需 2× 才起算 → 0/14；内存减少 ≥30% 满分 → **4/4**。

原始 JSON：`results/bench_phone_20261124.json`、`results/bench_emulator_20261124.json`。

## OpenCL（K80）路径（2026-11-24）

已额外构建并打包 GPU 版本：

- `libmtmdcli_opencl.so`：`-DGGML_OPENCL=ON -DGGML_OPENCL_TARGET_VERSION=200`（OpenCL 2.0 API）。
- `libOpenCL.so`：Khronos ICD loader（从 `OCL_ICD_VENDORS` 目录读取 `*.icd`，内容为厂商驱动路径）。
- App 的「单次(GPU)」按钮 / `--ez gpu true`：使用 `-ngl 99 --mmproj-offload`。

小米 11 上实测：ICD loader 已加载，但报 `platform IDs not available` ——
该机没有 `/vendor/etc/OpenCL/vendor.cl`，且 Adreno 642 驱动对 llama.cpp 的 kernel 编译失败（err=−6）。
K80（骁龙 8 Gen 3，`/vendor/etc/OpenCL/vendor.cl` 通常存在）预期可用，需在真机复测。

如果 K80 上仍报 platform 不可用，把该机 `/vendor/lib64/libOpenCL.so` 拷到 App 私有目录，
并把 `files/icd/vendor.icd` 内容改成该路径即可。

## 大核亲和性（2026-11-24，+18%）

真机拓扑（小米 11 青春版）：cpu0–3 = 1.9GHz（A55），cpu4–6 = 2.2GHz，cpu7 = 2.4GHz（A78）。

把生成与 prefill 都钉到大核后：

| 配置 | 墙钟（中位） | CPU 时间 |
|---|---:|---:|
| 优化后（原，`-tb 6`，不钉核） | 22.15s | 102.6s |
| 优化后（`-t 4 -tb 4` + `-Cr/-Crb` 大核） | **18.17s（−18%）** | **70s（−32%）** |
| 优化前（原始构建） | 30.72–36.68s | 102–124s |

App 现在自动读取 `cpufreq/cpuinfo_max_freq`，选 ≥ 最快核 85% 的 CPU 组成 mask
（小米 11 → `0xF0`；K80 8 Gen 3 → 自动得到它的 6 个大核），不写死 4–7。

### 更新后的双二进制 3+3（2026-11-24 23:40）

| 组 | 中位墙钟 | 峰值内存 |
|---|---:|---:|
| 优化前 | 36.68s | 3579MB |
| 优化后（钉核） | **20.31s** | 504MB |
| 加速 | **1.81×** | **−85.9%** |

原始 JSON：`results/bench_phone_20261124_pinned.json`。
按官方规则：速度仍需 2×（0/14）；内存 4/4；**CPU 时间 −32% ≥ 10% → CPU/GPU 项可主张 2 分**（待主办方口径确认）。

### ICD 链路修正（2026-11-25）

App 无法 dlopen `/vendor/lib64/libOpenCL.so` 的绝对路径（platform 枚举失败）。修正：
把厂商库拷到 App 外部可读目录，`prepareIcd` 优先把 `vendor.icd` 指向该副本：

```bash
adb shell cp /vendor/lib64/libOpenCL.so /sdcard/Android/data/com.kuaishou.edgevlm/files/libOpenCL_vendor.so
adb shell chmod 644 /sdcard/Android/data/com.kuaishou.edgevlm/files/libOpenCL_vendor.so
```

修正后 GPU 路径在小米 11 上**不再秒退**，进入 OpenCL 初始化并卡在 Adreno 642 的 kernel 编译
（该驱动不支持 llama.cpp 的 CL kernel）。K80 上预期可过。
另外加了 **300s 看门狗**，坏驱动不会挂死 App。

## 干净环境权威基准（2026-11-25 11:32，重启后、QQ 已禁用）

| 组 | 墙钟（3 次） | 中位 | 峰值内存 |
|---|---|---:|---:|
| 优化前 | 29.60 / 30.69 / 33.94 | **30.69s** | 3577MB |
| 优化后（钉核） | 18.41 / 18.53 / 20.60 | **18.53s** | 504MB |
| **加速** | | **1.66×** | **−85.9%** |

CPU 时间（同环境）：优化前 107–150s（默认 ctx 3.5GB 触发回收，抖动大），优化后 **73s** → **−32% 起**。

> 注：此前 1.81× 的 before 臂在热机+被 QQ 占用时测得（36.68s），偏大；
> 干净 3+3 的权威值 **1.66×**。单次冷机 after 最好 16.56s（对应 ~1.85×）。

原始 JSON：`results/bench_phone_20261125_clean.json`。

## Vulkan 后端（2026-11-25，首次打通构建，真机待验）

OpenCL 在 Adreno 642 上卡在 kernel 编译，因此额外构建了 Vulkan 后端：

```bash
brew install shaderc spirv-headers glslang vulkan-headers
NDK=$ANDROID_HOME/ndk/28.2.13676358
cmake -S ../../llama.cpp -B ../../build-arm64-vulkan \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_VULKAN=ON \
  -DVulkan_GLSLC_EXECUTABLE=/opt/homebrew/bin/glslc \
  -DSPIRV-Headers_DIR="$(brew --prefix spirv-headers)/share/cmake/SPIRV-Headers" \
  -DCMAKE_CXX_FLAGS="-isystem $(brew --prefix vulkan-headers)/include"
cmake --build ../../build-arm64-vulkan --target llama-mtmd-cli -j8
$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip --strip-all \
  ../../build-arm64-vulkan/bin/llama-mtmd-cli \
  -o app/src/main/jniLibs/arm64-v8a/libmtmdcli_vulkan.so
```

两个坑：
1. `ANDROID_PLATFORM=26` 的 stub 没有 Vulkan 1.1 符号（链接报 `vkGetPhysicalDeviceFeatures2` 未定义），必须 ≥28；
2. NDK sysroot 只有 `vulkan.h`，没有 `vulkan.hpp`，需要 brew `vulkan-headers`。

集成情况：
- 单次：`--ez run true --ez vk true`（App 内也新增「单次(Vulkan)」按钮）
- 对照基准：`--ez bench_vk true`（CPU 优化后 3 次 vs Vulkan 3 次交替）→ `files/bench_vk_results.json`
- 该 JSON 会记录 `same_answer` 以及两路输出的完整答案，用于确认 Vulkan 的数值路径没有改变结果

已验证：模拟器 `-gpu host -feature Vulkan` 下 `--list-devices` 能枚举到 Vulkan 设备，但
`createDevice: ErrorExtensionNotPresent`，无法运行推理。**真机（Adreno 642/750）尚未验证**。
