# Reference output for the browser test: the Python onnxruntime greedy text for each WAV file in a folder, with the same int8 model
# the browser loads. Writes JSON to --out (keep it outside the repo: model output on test clips).
# Usage: pixi run python web/spike/make_reference.py data/sample/ky --model nemo-ky-10ep-noise-int8 --out <file.json>
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import lm_decode  # noqa: E402
import models  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", type=Path)
    ap.add_argument("--model", default="nemo-ky-10ep-noise-int8")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    model = models.load_model(a.model, num_threads=a.threads, device="cpu")
    rows = []
    for wav in sorted(a.clips.glob("*.wav")):
        audio, sr = sf.read(wav, dtype="float32")
        assert sr == 16000 and audio.ndim == 1, f"{wav.name}: expected 16 kHz mono"
        start = time.perf_counter()
        lp = model.logprobs(audio)
        seconds = time.perf_counter() - start
        rows.append({"clip": wav.name, "text": lm_decode.greedy_text(lp, model.labels), "frames": int(lp.shape[0]),
                     "mean_max_logprob": float(np.max(lp, axis=-1).mean()), "audio_s": len(audio) / sr, "run_s": seconds})
        print(f"{wav.name}: {rows[-1]['frames']} frames, {seconds:.2f} s")
    a.out.write_text(json.dumps({"model": a.model, "threads": a.threads, "clips": rows}, ensure_ascii=False, indent=1))
    print(f"wrote {a.out}")
