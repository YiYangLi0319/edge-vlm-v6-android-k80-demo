#!/usr/bin/env bash
# Build the Android demo end-to-end (native CLI + APK).
#
# Requires:
#   - JDK 17+ (with jlink)            -> JAVA_HOME
#   - Android SDK (compileSdk 36)     -> ANDROID_HOME
#   - Android NDK 28.x                -> $ANDROID_HOME/ndk/28.2.13676358
#
# Usage:  JAVA_HOME=/path/to/jdk ./build_android.sh [--skip-native]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA="$HERE/llama.cpp"
APP="$HERE/app-android"
NDK="${ANDROID_HOME:?set ANDROID_HOME}/ndk/28.2.13676358"
TOOLCHAIN="$NDK/build/cmake/android.toolchain.cmake"
STRIP="$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/llvm-strip"

if [[ "${1:-}" != "--skip-native" ]]; then
  cmake -S "$LLAMA" -B "$HERE/build-arm64" -G "Unix Makefiles" \
    -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF

  cmake --build "$HERE/build-arm64" --target llama-mtmd-cli -j"$(sysctl -n hw.ncpu)"

  # NB: in-place llvm-strip silently truncates this binary to 24 B on this host;
  # only the explicit-output (-o) form is reliable.
  "$STRIP" -o "$APP/app/src/main/jniLibs/arm64-v8a/libmtmdcli.so" \
    --strip-all "$HERE/build-arm64/bin/llama-mtmd-cli"

  LIBOMP="$NDK/toolchains/llvm/prebuilt/darwin-x86_64/lib/clang/19/lib/linux/aarch64/libomp.so"
  cp "$LIBOMP" "$APP/app/src/main/jniLibs/arm64-v8a/libomp.so"
fi

cd "$APP"
./gradlew assembleDebug --no-daemon
echo "APK: $APP/app/build/outputs/apk/debug/app-debug.apk"
