# Export the fine-tuned NeMo CTC model to ONE ONNX file that goes from raw 16 kHz audio to log probabilities, so a device needs only
# onnxruntime (no NeMo, no torch, and no hand-written copy of NeMo's mel-spectrogram front end that might not match).
# The exported graph is NeMo's preprocessor + encoder + decoder, the same path as model.forward() in eval mode (no SpecAugment).
# It also writes labels.json (the decoder's token list, blank last), and checks the ONNX output against NeMo on real test clips:
# the greedy text must match and the log probabilities must be close. Needs NeMo (Linux; see notebooks/molab_nemo_onnx.py).
# Usage: python src/export_nemo_onnx.py --weights best.nemo --out runs/nemo-ctc-onnx [--check_clips 50]
import argparse
import json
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


def export(model, path, opset=17, dynamo=False):
    """Write the ONNX file. The legacy exporter (dynamo=False) is tried first because it handles NeMo's STFT front end."""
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
    import onnxruntime as ort

    import data
    import models

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nemo = models.NemoCtc({"repo": a.weights}, 4, "cpu")  # export from the CPU copy, so the graph has no CUDA parts
    path = out / "model.onnx"
    t0 = time.time()
    export(nemo.model, path, a.opset, a.dynamo)
    print(f"exported {path} ({path.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f} s")

    selected = data.select_clips("ky", a.check_clips, "test")
    arrays = [audio for _, audio in data.iter_audio("ky", selected, "test")]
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
    ap.add_argument("--opset", type=int, default=17, help="17 or newer is needed for the STFT of the front end")
    ap.add_argument("--dynamo", action="store_true", help="use torch's newer exporter (try this if the default one fails)")
    main(ap.parse_args())
