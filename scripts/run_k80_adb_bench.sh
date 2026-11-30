#!/usr/bin/env bash
# 1-command automated Redmi K80 (24117RK2CC) benchmark runner via ADB / Testin remote ADB.
# Usage:
#   ./scripts/run_k80_adb_bench.sh [APK_PATH] [OUT_DIR]
# Example:
#   adb connect <REMOTE_ADB_HOST>:<PORT>
#   ./scripts/run_k80_adb_bench.sh ../../k80-bench-v6.0.apk results/k80_final
set -euo pipefail

APK="${1:-}"
OUT_DIR="${2:-results/k80_final}"
PKG="com.kuaishou.edgevlm"
ACT="${PKG}/.MainActivity"
mkdir -p "$OUT_DIR"

echo "=== 1. Checking ADB device ==="
adb devices -l
MODEL=$(adb shell getprop ro.product.model | tr -d '\r')
SDK=$(adb shell getprop ro.build.version.sdk | tr -d '\r')
echo "Connected device: ${MODEL} (SDK ${SDK})"

if [[ -n "$APK" ]]; then
  echo "=== 2. Installing APK: $APK ==="
  adb install -r -g "$APK"
fi

echo "=== 3. Launching 5-group K80 full benchmark (G0_base -> G1_cpu6 -> G2_clViT -> G3_cl99 -> G4_clQ3K) ==="
adb logcat -c
adb shell am force-stop "$PKG" || true
adb shell am start -n "$ACT" --ez bench_k80_all true

echo "=== 4. Waiting for completion (streaming K80BENCH / EdgeVLM progress) ==="
# Poll until K80BENCH JSON parts appear in logcat or 12 min timeout
START_TS=$(date +%s)
while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_TS))
  if (( ELAPSED > 780 )); then
    echo "TIMEOUT after ${ELAPSED}s!" >&2
    break
  fi
  if adb logcat -d -s K80BENCH:I | grep -q "\[PART 1/"; then
    sleep 3
    echo "K80BENCH JSON detected after ${ELAPSED}s!"
    break
  fi
  sleep 5
  echo -n "."
done
echo ""

echo "=== 5. Extracting JSON report + screenshot ==="
adb logcat -d -s K80BENCH:I > "${OUT_DIR}/k80bench_logcat.txt"
python3 - "${OUT_DIR}/k80bench_logcat.txt" "${OUT_DIR}/k80_bench_report.json" <<'PY'
import re, sys, json
raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
chunks = {}
cur = None
for line in raw.splitlines():
    m = re.search(r"K80BENCH:\s*\[PART\s+(\d+)/(\d+)\]", line)
    if m:
        cur = int(m.group(1))
        chunks[cur] = []
        continue
    if cur is not None:
        idx = line.find("K80BENCH:")
        if idx >= 0:
            chunks[cur].append(line[idx + len("K80BENCH:"):].lstrip(" "))
text = "\n".join("\n".join(chunks[k]) for k in sorted(chunks))
# Trim to outer JSON object
s, e = text.find("{"), text.rfind("}")
if s >= 0 and e > s:
    obj = json.loads(text[s:e+1])
    open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    print(f"SAVED valid JSON ({len(obj.get('results', []))} groups) -> {sys.argv[2]}")
else:
    print("WARN: Could not reassemble JSON from logcat; check Download/ folder on device.")
PY

# Also pull MediaStore copy from /sdcard/Download/ as backup
LATEST_DL=$(adb shell "ls -t /sdcard/Download/k80_bench_report*.json 2>/dev/null | head -n 1" | tr -d '\r')
if [[ -n "$LATEST_DL" ]]; then
  adb pull "$LATEST_DL" "${OUT_DIR}/k80_bench_report_mediastore.json" || true
fi

adb exec-out screencap -p > "${OUT_DIR}/k80_scoreboard.png" || true
echo "=== DONE! Artifacts saved in ${OUT_DIR}/ ==="
ls -lh "${OUT_DIR}/"
