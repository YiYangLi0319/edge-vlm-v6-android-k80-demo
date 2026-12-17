#!/usr/bin/env bash
# End-to-end Android Demo Builder (all native arm64-v8a binaries + APK).
#
# By default (`--skip-native`), builds the APK directly using the prebuilt
# arm64-v8a binaries already shipped in app-android/app/src/main/jniLibs/arm64-v8a/.
#
# With `--rebuild-native` (or no args when jniLibs is missing), clones upstream
# llama.cpp at the exact pinned commit (212c547fe908b288f6659d48741e6ffac1ff409c),
# applies patches/llama_cpp_k80_opencl_resident.patch, and cross-compiles all
# arm64-v8a targets:
#   - libmtmdcli_base.so (+ shared libs)  : unmodified baseline (armv8.0, no dotprod)
#   - libmtmdcli.so                        : armv8.2-a+dotprod static CPU build
#   - libmtmdcli_k80.so                    : armv8.6-a+dotprod+i8mm+fp16 + KleidiAI (Redmi K80)
#   - libmtmdcli_opencl.so                 : Adreno 750 OpenCL + load-time F16/Q8_0 remap
#   - libmtmdcli_vulkan.so (optional)      : Vulkan backend (requires glslc / Vulkan SDK)
#
# Requires:
#   - JDK 17+                              -> JAVA_HOME
#   - Android SDK (compileSdk 36)          -> ANDROID_HOME
#   - Android NDK r26+ (tested 28.2)       -> ANDROID_NDK (or $ANDROID_HOME/ndk/<ver>)
#
# Usage:
#   ./scripts/build_android.sh --skip-native       # Fast APK build using shipped jniLibs
#   ./scripts/build_android.sh --rebuild-native    # Full C++ cross-compile + APK build
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$REPO_ROOT/app-android"
JNILIBS="$APP/app/src/main/jniLibs/arm64-v8a"
NATIVE_DIR="$REPO_ROOT/native"
LLAMA="$NATIVE_DIR/llama.cpp"
PATCH="$REPO_ROOT/patches/llama_cpp_k80_opencl_resident.patch"
LLAMA_COMMIT="212c547fe908b288f6659d48741e6ffac1ff409c"

MODE="${1:---skip-native}"
if [[ "$MODE" != "--skip-native" && "$MODE" != "--rebuild-native" ]]; then
  echo "Usage: $0 [--skip-native | --rebuild-native]" >&2
  exit 1
fi

if [[ "$MODE" == "--rebuild-native" ]]; then
  : "${ANDROID_HOME:?Please set ANDROID_HOME}"
  if [[ -z "${ANDROID_NDK:-}" ]]; then
    ANDROID_NDK="$(ls -d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -n 1)"
  fi
  [[ -d "$ANDROID_NDK" ]] || { echo "ERROR: Android NDK not found. Set ANDROID_NDK." >&2; exit 1; }

  TOOLCHAIN="$ANDROID_NDK/build/cmake/android.toolchain.cmake"
  HOST_TAG="$(ls "$ANDROID_NDK/toolchains/llvm/prebuilt" | head -n 1)"
  STRIP="$ANDROID_NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/llvm-strip"
  NCPU="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"

  mkdir -p "$NATIVE_DIR" "$JNILIBS"

  if [[ ! -d "$LLAMA/.git" ]]; then
    echo "=== 1. Cloning upstream llama.cpp @ $LLAMA_COMMIT ==="
    git clone --no-checkout https://github.com/ggml-org/llama.cpp.git "$LLAMA"
    git -C "$LLAMA" checkout "$LLAMA_COMMIT"
    echo "=== 2. Applying patches/llama_cpp_k80_opencl_resident.patch ==="
    git -C "$LLAMA" apply "$PATCH"
  else
    echo "=== Using existing $LLAMA ==="
  fi

  COMMON_CMAKE=(
    -G "Unix Makefiles"
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN"
    -DANDROID_ABI=arm64-v8a
    -DANDROID_PLATFORM=android-26
    -DANDROID_STL=c++_static
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_CURL=OFF
    -DGGML_NATIVE=OFF
  )

  # (a) ARMv8.2+dotprod generic static CPU build -> libmtmdcli.so
  echo "=== 3a. Building libmtmdcli.so (armv8.2-a+dotprod) ==="
  cmake -S "$LLAMA" -B "$NATIVE_DIR/build-arm64" "${COMMON_CMAKE[@]}" \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_CPU_KLEIDIAI=OFF -DGGML_OPENCL=OFF -DGGML_VULKAN=OFF
  cmake --build "$NATIVE_DIR/build-arm64" --target llama-mtmd-cli -j"$NCPU"
  "$STRIP" -o "$JNILIBS/libmtmdcli.so" --strip-all "$NATIVE_DIR/build-arm64/bin/llama-mtmd-cli"

  # (b) Redmi K80 ARMv8.6+i8mm+fp16 + KleidiAI static CPU build -> libmtmdcli_k80.so
  echo "=== 3b. Building libmtmdcli_k80.so (armv8.6-a+dotprod+i8mm+fp16 + KleidiAI) ==="
  cmake -S "$LLAMA" -B "$NATIVE_DIR/build-arm64-k80" "${COMMON_CMAKE[@]}" \
    -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 -DGGML_CPU_KLEIDIAI=ON -DGGML_OPENCL=OFF -DGGML_VULKAN=OFF
  cmake --build "$NATIVE_DIR/build-arm64-k80" --target llama-mtmd-cli -j"$NCPU"
  "$STRIP" -o "$JNILIBS/libmtmdcli_k80.so" --strip-all "$NATIVE_DIR/build-arm64-k80/bin/llama-mtmd-cli"

  # (c) Adreno 750 OpenCL + Load-Time F16/Q8_0 Remap build -> libmtmdcli_opencl.so
  # Note: link against native/libOpenCL_stub.so ONLY at link time; NEVER ship libOpenCL.so inside jniLibs!
  echo "=== 3c. Building libmtmdcli_opencl.so (Adreno 750 OpenCL + F16/Q8_0 remap) ==="
  cmake -S "$LLAMA" -B "$NATIVE_DIR/build-arm64-opencl" "${COMMON_CMAKE[@]}" \
    -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16 -DGGML_CPU_KLEIDIAI=ON \
    -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_VULKAN=OFF \
    -DOpenCL_INCLUDE_DIR="$NATIVE_DIR/opencl-headers" \
    -DOpenCL_LIBRARY="$NATIVE_DIR/libOpenCL_stub.so"
  cmake --build "$NATIVE_DIR/build-arm64-opencl" --target llama-mtmd-cli -j"$NCPU"
  "$STRIP" -o "$JNILIBS/libmtmdcli_opencl.so" --strip-all "$NATIVE_DIR/build-arm64-opencl/bin/llama-mtmd-cli"

  # Copy OpenMP runtime from NDK
  LIBOMP="$(find "$ANDROID_NDK/toolchains/llvm/prebuilt/$HOST_TAG/lib" -path '*/aarch64/libomp.so' | head -n 1)"
  if [[ -n "$LIBOMP" ]]; then
    cp "$LIBOMP" "$JNILIBS/libomp.so"
  fi

  # (d) Build In-Process Main-PID JNI Shared Libraries (libedgevlm_jni.so + libedgevlm_jni_cpu.so)
  echo "=== 3d. Building In-Process JNI libraries (libedgevlm_jni.so & libedgevlm_jni_cpu.so) ==="
  CXX="$ANDROID_NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/clang++"
  SYSROOT="$ANDROID_NDK/toolchains/llvm/prebuilt/$HOST_TAG/sysroot"
  JNI_SRC="$APP/app/src/main/cpp/edgevlm_jni.cpp"
  JNI_TMP="$NATIVE_DIR/build-jni"
  mkdir -p "$JNI_TMP"
  cp "$NATIVE_DIR/libOpenCL_stub.so" "$JNI_TMP/libOpenCL.so"

  "$CXX" --target=aarch64-none-linux-android26 --sysroot="$SYSROOT" \
    -std=c++17 -O3 -DNDEBUG -fPIC -DANDROID \
    -fdata-sections -ffunction-sections -funwind-tables -fstack-protector-strong \
    -I"$LLAMA/include" -I"$LLAMA/ggml/include" -I"$LLAMA/common" -I"$LLAMA/tools/mtmd" -I"$LLAMA/vendor" \
    -c "$JNI_SRC" -o "$JNI_TMP/edgevlm_jni.o"

  "$CXX" --target=aarch64-none-linux-android26 --sysroot="$SYSROOT" \
    -shared -O3 -DNDEBUG -static-libstdc++ -Wl,-soname,libedgevlm_jni.so \
    -Wl,--build-id=sha1 -Wl,--no-rosegment -Wl,--no-undefined -Wl,--gc-sections \
    "$JNI_TMP/edgevlm_jni.o" \
    "$NATIVE_DIR/build-arm64-opencl/common/libllama-common.a" \
    "$NATIVE_DIR/build-arm64-opencl/tools/mtmd/libmtmd.a" \
    "$NATIVE_DIR/build-arm64-opencl/common/libllama-common-base.a" \
    "$NATIVE_DIR/build-arm64-opencl/vendor/cpp-httplib/libcpp-httplib.a" \
    "$NATIVE_DIR/build-arm64-opencl/src/libllama.a" \
    "$NATIVE_DIR/build-arm64-opencl/ggml/src/libggml.a" \
    "$NATIVE_DIR/build-arm64-opencl/ggml/src/libggml-cpu.a" \
    "$NATIVE_DIR/build-arm64-opencl/_deps/kleidiai-build/libkleidiai.a" \
    "$NATIVE_DIR/build-arm64-opencl/ggml/src/ggml-opencl/libggml-opencl.a" \
    "$NATIVE_DIR/build-arm64-opencl/ggml/src/libggml-base.a" \
    "$NATIVE_DIR/build-arm64-opencl/vendor/hash/libvendor-hash.a" \
    "$LIBOMP" -L"$JNI_TMP" -lOpenCL -llog -pthread -lm -ldl -latomic \
    -o "$JNI_TMP/libedgevlm_jni_unstripped.so"
  "$STRIP" -o "$JNILIBS/libedgevlm_jni.so" --strip-unneeded "$JNI_TMP/libedgevlm_jni_unstripped.so"

  "$CXX" --target=aarch64-none-linux-android26 --sysroot="$SYSROOT" \
    -shared -O3 -DNDEBUG -static-libstdc++ -Wl,-soname,libedgevlm_jni_cpu.so \
    -Wl,--build-id=sha1 -Wl,--no-rosegment -Wl,--no-undefined -Wl,--gc-sections \
    "$JNI_TMP/edgevlm_jni.o" \
    "$NATIVE_DIR/build-arm64-k80/common/libllama-common.a" \
    "$NATIVE_DIR/build-arm64-k80/tools/mtmd/libmtmd.a" \
    "$NATIVE_DIR/build-arm64-k80/common/libllama-common-base.a" \
    "$NATIVE_DIR/build-arm64-k80/vendor/cpp-httplib/libcpp-httplib.a" \
    "$NATIVE_DIR/build-arm64-k80/src/libllama.a" \
    "$NATIVE_DIR/build-arm64-k80/ggml/src/libggml.a" \
    "$NATIVE_DIR/build-arm64-k80/ggml/src/libggml-cpu.a" \
    "$NATIVE_DIR/build-arm64-k80/_deps/kleidiai-build/libkleidiai.a" \
    "$NATIVE_DIR/build-arm64-k80/ggml/src/libggml-base.a" \
    "$NATIVE_DIR/build-arm64-k80/vendor/hash/libvendor-hash.a" \
    "$LIBOMP" -llog -pthread -lm -ldl -latomic \
    -o "$JNI_TMP/libedgevlm_jni_cpu_unstripped.so"
  "$STRIP" -o "$JNILIBS/libedgevlm_jni_cpu.so" --strip-unneeded "$JNI_TMP/libedgevlm_jni_cpu_unstripped.so"
fi

echo "=== 4. Verifying jniLibs/arm64-v8a/ binaries ==="
ls -lh "$JNILIBS"
if [[ -f "$JNILIBS/libOpenCL.so" ]]; then
  echo "ERROR: libOpenCL.so must NOT be placed in jniLibs (Android 16 uses /vendor/lib64/libOpenCL.so)!" >&2
  exit 1
fi

echo "=== 5. Building Android APK ==="
cd "$APP"
./gradlew assembleDebug --no-daemon
echo "SUCCESS! APK built at: $APP/app/build/outputs/apk/debug/app-debug.apk"
