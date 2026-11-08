# Export the fine-tuned NeMo CTC model to ONE ONNX file that goes from raw 16 kHz audio to log probabilities, so a device needs only
# onnxruntime (no NeMo, no torch, and no hand-written copy of NeMo's mel-spectrogram front end that might not match).
# The exported graph is NeMo's preprocessor + encoder + decoder, the same path as model.forward() in eval mode (no SpecAugment).
# It also writes labels.json (the decoder's token list, blank last), and checks the ONNX output against NeMo on real test clips:
# the greedy text must match and the log probabilities must be close. Needs NeMo (Linux; the runner calls it for experiments with onnx: true).
# Usage: python src/export_nemo_onnx.py --weights best.nemo --out runs/nemo-ctc-onnx [--check_clips 50] [--language en]
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import lm_decode


def wave_to_logprobs(model):
    """A torch module: (audio [1, samples] float32, length [1] int64) -> (log_probs [1, frames, outputs], frames [1])."""
    import torch

    class WaveToLogProbs(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.preprocessor, self.encoder, self.decoder = m.preprocessor, m.encoder, m.decoder

        def forward(self, audio, length):
            feats, feats_len = self.preprocessor(input_signal=audio, length=length)
            encoded, encoded_len = self.encoder(audio_signal=feats, length=feats_len)
            return self.decoder(encoder_output=encoded), encoded_len

    return WaveToLogProbs(model).eval()


def export(model, path, opset=18, dynamo=True):
    """Write the ONNX file. The newer exporter (dynamo=True) is needed: the legacy one fails on the complex STFT of NeMo's front end
    (tested on molab, 7 Nov 2026). It stores the weights next to the graph in model.onnx.data (about 506 MB)."""
    import torch

    wrapper = wave_to_logprobs(model)
    audio = torch.randn(1, 16000 * 5)
    length = torch.tensor([audio.shape[1]], dtype=torch.int64)
    with torch.no_grad():
        torch.onnx.export(wrapper, (audio, length), str(path), input_names=["audio", "length"], output_names=["log_probs", "frames"],
                          dynamic_axes={"audio": {1: "samples"}, "log_probs": {1: "frames"}}, opset_version=opset, dynamo=dynamo)


def compare(nemo_logprobs, onnx_logprobs, labels):
    """How close the ONNX output is to NeMo's: share of clips with the same greedy text, and the largest log-probability difference
    (over clips with the same number of frames)."""
    same_text = [lm_decode.greedy_text(a, labels) == lm_decode.greedy_text(b, labels) for a, b in zip(nemo_logprobs, onnx_logprobs)]
    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(nemo_logprobs, onnx_logprobs) if a.shape == b.shape]
    return {"clips": len(same_text), "same_greedy_text_%": round(100 * sum(same_text) / len(same_text), 1),
            "same_frame_count_%": round(100 * len(diffs) / len(same_text), 1), "max_abs_logprob_diff": round(max(diffs), 4) if diffs else None}


def onnx_logprobs(session, arrays):
    out = []
    for a in arrays:
        audio = np.asarray(a, dtype=np.float32)[None, :]
        out.append(session.run(["log_probs"], {"audio": audio, "length": np.array([audio.shape[1]], dtype=np.int64)})[0][0])
    return out


def main(a):
    # Export and check on the CPU only. With a GPU visible, NeMo 3.0's normalize_batch runs a data-dependent check
    # (torch.any(seq_len == 1).item()) that torch.export cannot trace (FastConformer and Parakeet failed on molab, 7 Nov 2026).
    # It must be set before torch first touches CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import onnxruntime as ort

    import data
    import models

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nemo = models.NemoCtc({"repo": a.weights}, 4, "cpu")  # export from the CPU copy, so the graph has no CUDA parts
    path = out / "model.onnx"
    t0 = time.time()
    export(nemo.model, path, a.opset, not a.legacy)
    size = sum(f.stat().st_size for f in out.glob("model.onnx*")) / 1e6
    print(f"exported {path} ({size:.0f} MB with its weights file) in {time.time() - t0:.0f} s")

    selected = data.select_clips(a.language, a.check_clips, "test")
    arrays = [audio for _, audio in data.iter_audio(a.language, selected, "test")]
    reference = lm_decode.get_logprobs(nemo.model, arrays)
    labels = lm_decode.model_labels(nemo.model, reference[0].shape[1])
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = compare(reference, onnx_logprobs(session, arrays), labels)
    print("ONNX against NeMo on test clips:", result)
    (out / "check.json").write_text(json.dumps(result, indent=1))
    assert result["same_greedy_text_%"] >= 98.0, "the ONNX model does not reproduce NeMo's text: do not use it"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="the fine-tuned .nemo file")
    ap.add_argument("--out", default="runs/nemo-ctc-onnx")
    ap.add_argument("--check_clips", type=int, default=50, help="test clips (stratified sample) for the NeMo-against-ONNX check")
    ap.add_argument("--opset", type=int, default=18, help="18: the newer exporter writes 18 and cannot convert the Pad step down to 17")
    ap.add_argument("--legacy", action="store_true", help="use torch's legacy exporter (fails on the STFT front end)")
    ap.add_argument("--language", choices=["ky", "en"], default="ky", help="test clips of this dataset for the NeMo-against-ONNX check")
    main(ap.parse_args())
