#!/usr/bin/env bash
# One CPU benchmark for every model in the cost table: same machine, same 10 sample clips per language (data/sample/<language>),
# the same thread counts (10, 4, 2), one fresh process per thread count. Rows go to results/cpu_benchmark_mac.csv with the CPU name and
# the share of CPU in use by other programs just before timing (cpu_busy_pct), so a busy machine shows in the table.
# Before each model: one untimed 1-clip run (downloads and caches the weights, so load_s is not a download time), then a wait until
# CPU use is below MAX_BUSY percent (at most 10 minutes; the row still records the value it ran at).
# Usage (Mac): caffeinate -i bash scripts/cpu_benchmark_all.sh      Close other heavy programs first; keep the Mac plugged in.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=results/cpu_benchmark_mac.csv
MAX_BUSY=${MAX_BUSY:-15}
THREADS="10 4 2"
KY="nemo-ky-10ep-noise-int8 nemo-ky-10ep-noise-onnx nemo-ky-10ep-int8 nemo-ky-10ep-onnx w2vbert-ky-ft-3ep-int8 whisper-small-cdli whisper-ky-cdli"
EN="fastconformer-en-10ep-noise-int8 fastconformer-en-10ep-noise-onnx fastconformer-en-10ep-int8 fastconformer-en-10ep-onnx parakeet-ctc-en-onnx whisper-small-ug-en-ft whisper-en-cdli"

wait_for_quiet() {
  for _ in $(seq 60); do
    busy=$(pixi run python -c "import psutil; print(psutil.cpu_percent(interval=3))" 2>/dev/null | tail -1)
    if awk -v b="$busy" -v m="$MAX_BUSY" 'BEGIN{exit !(b < m)}'; then return; fi
    echo "  CPU $busy% busy, waiting"; sleep 7
  done
  echo "  CPU still $busy% busy after 10 minutes, running anyway"
}

bench() {  # $1 language, $2 model
  # resume: a model that already has a row for every thread count in $OUT is not measured again
  done_rows=$(grep -c "^$2," "$OUT" 2>/dev/null || true)
  if [ "${done_rows:-0}" -ge "$(echo $THREADS | wc -w)" ]; then echo "== $2 ($1): already done, skipped"; return; fi
  echo "== $2 ($1)"
  pixi run python src/cpu_benchmark.py "$2" --language "$1" --threads 10 --clips 1 --out "$(mktemp -t cpu_warm).csv" > /dev/null
  for t in $THREADS; do
    wait_for_quiet
    pixi run python src/cpu_benchmark.py "$2" --language "$1" --threads "$t" --out "$OUT"
  done
}

for m in $KY; do bench ky "$m"; done
for m in $EN; do bench en "$m"; done
echo "done: $OUT"
