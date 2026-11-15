#!/usr/bin/env bash
# Downloads the onnxruntime-web files the browser app needs into web/vendor/ort/ (git-ignored, about 15 MB).
# Single-threaded and multi-threaded WebAssembly both use these files; no WebGPU build.
# Usage: bash web/fetch_ort.sh
set -euo pipefail
VERSION="1.31.1"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/vendor/ort"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

(cd "$TMP" && npm pack "onnxruntime-web@$VERSION" --silent >/dev/null && tar xzf "onnxruntime-web-$VERSION.tgz")
mkdir -p "$OUT"
for f in ort.wasm.min.js ort.wasm.min.mjs ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm; do
  cp "$TMP/package/dist/$f" "$OUT/"
done
cp "$TMP/package/LICENSE" "$OUT/LICENSE" 2>/dev/null || true
echo "$VERSION" > "$OUT/VERSION"
echo "onnxruntime-web $VERSION in $OUT"
ls -la "$OUT"
