import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import export_nemo_onnx as ex
import lm_decode
import models


def _lp(ids, n):
    out = np.full((len(ids), n), -10.0, dtype=np.float32)
    for t, i in enumerate(ids):
        out[t, i] = -0.01
    return out


LABELS = lm_decode.pieces_to_labels(["<unk>", "▁mu", "▁ha", "ri"])   # blank is index 4


def test_compare_counts_same_text_and_the_largest_difference():
    a = [_lp([1, 4, 2], 5), _lp([1, 2], 5), _lp([2, 3], 5)]
    b = [_lp([1, 4, 2], 5) + 0.001, _lp([1, 3], 5), _lp([2, 3, 4], 5)]   # same, different text, different frame count
    out = ex.compare(a, b, LABELS)
    assert out["clips"] == 3 and out["same_greedy_text_%"] == 66.7     # the third has an extra blank frame: same text
    assert out["same_frame_count_%"] == 66.7 and out["max_abs_logprob_diff"] > 9


class _FakeSession:
    def __init__(self, logprobs):
        self.logprobs, self.seen = logprobs, []

    def run(self, names, feeds):
        self.seen.append((names, feeds["audio"].shape, feeds["length"].tolist()))
        return [self.logprobs[None]]


def test_onnx_nemo_model_feeds_raw_audio_and_decodes_greedily():
    m = models.OnnxNemoCtc.__new__(models.OnnxNemoCtc)
    m.session, m.labels = _FakeSession(_lp([1, 1, 4, 2, 3], 5)), LABELS
    assert m.transcribe([np.zeros(800)]) == ["mu hari"]
    assert m.session.seen == [(["log_probs"], (1, 800), [800])]


def test_registry_has_the_onnx_nemo_model():
    spec = models.MODELS["nemo-ctc-onnx"]
    assert spec["family"] == "onnx_nemo_ctc" and spec["files"] == ["model.onnx", "model.onnx.data", "labels.json"]
    assert models.FAMILIES["onnx_nemo_ctc"] is models.OnnxNemoCtc
