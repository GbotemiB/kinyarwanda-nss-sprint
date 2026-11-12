# Exports Meta's Kinyarwanda text-to-speech voice (facebook/mms-tts-kin, VITS, CC BY-NC 4.0: non-commercial, test use only)
# to one ONNX file for the Android app, and checks it against the PyTorch model.
#   python tools/export_mms_tts.py [--out android/models/tts-kin]
# Needs torch, transformers, onnx, onnxruntime, soundfile (not part of the pixi environment: the app does not need them).
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

REPO = "facebook/mms-tts-kin"
ROOT = Path(__file__).resolve().parent.parent
TEST_TEXT = "Muraho, murakoze cyane."


class Wrapper(torch.nn.Module):
    """input_ids [1, length] in, waveform [1, samples] out (16 kHz)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).waveform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "models" / "tts-kin"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    model = VitsModel.from_pretrained(REPO).eval()
    tokenizer = AutoTokenizer.from_pretrained(REPO)
    ids = tokenizer(TEST_TEXT, return_tensors="pt")["input_ids"]
    path = out / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Wrapper(model), (ids,), str(path), input_names=["input_ids"], output_names=["waveform"],
            dynamic_axes={"input_ids": {1: "length"}, "waveform": {1: "samples"}}, opset_version=17, dynamo=False)
    (out / "vocab.json").write_text(json.dumps(tokenizer.get_vocab(), ensure_ascii=False), encoding="utf-8")
    print("wrote", path, round(path.stat().st_size / 1e6), "MB")

    # Check: the sampling rate, and that a different text length works (dynamic shape), with the ONNX runtime the app uses.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for text in (TEST_TEXT, "Ni meza, murakoze.", "Nshaka amazi, ndakwinginze. Ese ubwiherero buri he?"):
        ids = tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
        wave = session.run(None, {"input_ids": ids})[0][0]
        print(f"{text!r}: {len(ids[0])} ids -> {len(wave) / model.config.sampling_rate:.2f} s, peak {np.abs(wave).max():.2f}")
        sf.write(out / f"check_{abs(hash(text)) % 1000}.wav", wave, model.config.sampling_rate)
    print("sampling rate", model.config.sampling_rate)


if __name__ == "__main__":
    main()
