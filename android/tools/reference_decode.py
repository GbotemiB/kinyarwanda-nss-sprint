# Reference output for the Android parity test: runs the same int8 ONNX model with onnxruntime on a 16 kHz mono WAV and prints
# the verbatim text and per-word confidence with the project's own code (app/engine.py). Usage:
#   python tools/reference_decode.py <ky|en> <wav>
import json
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
# Same constants as src/lm_decode.py (not imported, to avoid its heavy dependencies).
UNK_LABELS = {"<unk>", "[UNK]", "<UNK>"}
WORD_MARK = "▁"

lang, wav = sys.argv[1], sys.argv[2]
with wave.open(wav) as w:
    assert w.getframerate() == 16000 and w.getnchannels() == 1
    audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
labels = json.loads((ROOT / "android" / "models" / lang / "labels.json").read_text(encoding="utf-8"))
session = ort.InferenceSession(str(ROOT / "android" / "models" / lang / "model.int8.onnx"), providers=["CPUExecutionProvider"])
lp = session.run(["log_probs"], {"audio": audio[None], "length": np.array([len(audio)], dtype=np.int64)})[0][0]


def words_with_confidence(logprobs, labels):  # same as app/engine.py, without importing its pandas/rapidfuzz dependencies
    blank = labels.index("")
    best = np.argmax(logprobs, axis=-1)
    words = [["", 1.0]]
    for i, t in enumerate(best):
        if t == blank or (i > 0 and t == best[i - 1]) or labels[t] in UNK_LABELS:
            continue
        prob = float(np.exp(logprobs[i, t]))
        for j, part in enumerate(labels[t].replace(WORD_MARK, " ").split(" ")):
            if j > 0:
                words.append(["", 1.0])
            if part:
                words[-1][0] += part
                words[-1][1] = min(words[-1][1], prob)
    return [{"word": w, "confidence": round(c, 3)} for w, c in words if w]


words = words_with_confidence(lp, labels)
print(json.dumps({"verbatim": " ".join(w["word"] for w in words), "words": words, "frames": int(lp.shape[0])}, ensure_ascii=False))
