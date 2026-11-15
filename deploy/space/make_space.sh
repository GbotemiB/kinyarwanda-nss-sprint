#!/usr/bin/env bash
# Makes the folder that becomes the Hugging Face Space (and the local Docker build context).
# Copies only what the app needs. Never copies data/ (the CDLI phrase files are dataset transcripts), results/ or paper/.
# Usage: bash deploy/space/make_space.sh <out_dir>
set -euo pipefail
OUT="${1:?usage: make_space.sh <out_dir>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/deploy/space"

# src/ files imported by app/engine.py (directly or through lm_decode, scoring, zero_shot, phrase_match)
SRC_FILES="config.py data.py make_sample.py models.py scoring.py zero_shot.py smoke_models.py lm_decode.py phrase_match.py"

mkdir -p "$OUT/app/static" "$OUT/app/phrases" "$OUT/src"
cp "$HERE/Dockerfile" "$HERE/requirements-app.txt" "$HERE/download_models.py" "$HERE/README.md" "$OUT/"
cp "$ROOT/app/engine.py" "$ROOT/app/server.py" "$OUT/app/"
cp "$ROOT/app/static/index.html" "$OUT/app/static/"
cp "$ROOT/app/phrases/"*_everyday.csv "$ROOT/app/phrases/ATTRIBUTION.txt" "$OUT/app/phrases/"
for f in $SRC_FILES; do cp "$ROOT/src/$f" "$OUT/src/"; done

# Safety check: nothing from data/ and no CDLI phrase file
if find "$OUT" -name "*_cdli.csv" -o -path "*/data/*" | grep -q .; then
  echo "ERROR: private files in $OUT" >&2; exit 1
fi
echo "Space folder ready: $OUT"
find "$OUT" -type f | sort
