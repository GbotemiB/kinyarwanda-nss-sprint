import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import finetune_whisper as fw
import models


class FakeTokenizer:
    """Every character is one token; 1 = start of transcript, 2 = end of text, 0 = padding."""

    pad_token_id = 0

    def __call__(self, text):
        return type("Out", (), {"input_ids": [1] + [ord(c) for c in text] + [2]})()

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["".join(chr(i) for i in row if i > 2) for row in ids]


def test_label_ids_strip_the_text_and_keep_short_targets_whole():
    assert fw.label_ids(FakeTokenizer(), "  ab ") == [1, ord("a"), ord("b"), 2]


def test_label_ids_cut_long_targets_but_keep_the_end_token():
    ids = fw.label_ids(FakeTokenizer(), "x" * 1000)
    assert len(ids) == fw.MAX_LABEL_TOKENS and ids[-1] == 2 and ids[0] == 1


def test_whisper_language_token_matches_the_cdli_decoding():
    assert fw.whisper_language("en") == "en"
    assert fw.whisper_language("ky") == "sw"  # CDLI decodes Kinyarwanda with the Swahili token


def test_collator_pads_labels_with_minus_100_and_drops_a_shared_start_token():
    collate = fw.WhisperCollator(decoder_start_token_id=1, pad_token_id=0)
    batch = collate([{"input_features": np.zeros((80, 3000)), "labels": [1, 5, 6, 2]},
                     {"input_features": np.ones((80, 3000)), "labels": [1, 7, 2]}])
    assert batch["input_features"].shape == (2, 80, 3000) and batch["input_features"].dtype == torch.float32
    assert batch["labels"].tolist() == [[5, 6, 2], [7, 2, -100]]


def test_collator_keeps_the_first_token_when_not_every_target_starts_with_it():
    collate = fw.WhisperCollator(decoder_start_token_id=1, pad_token_id=0)
    batch = collate([{"input_features": np.zeros((80, 3000)), "labels": [1, 5]},
                     {"input_features": np.zeros((80, 3000)), "labels": [9, 5]}])
    assert batch["labels"].tolist() == [[1, 5], [9, 5]]


def test_compute_metrics_treats_minus_100_as_padding_and_normalises():
    compute = fw.make_compute_metrics(FakeTokenizer())
    pred = type("P", (), {})()
    pred.predictions = np.array([[ord("A"), ord("b"), -100], [ord("c"), 0, 0]])  # "Ab" and "c": case is normalised away
    pred.label_ids = np.array([[ord("a"), ord("b"), -100], [ord("d"), -100, -100]])
    out = fw.make_compute_metrics(FakeTokenizer())(pred)
    assert out["wer"] == 0.5 and out["cer"] == pytest.approx(1 / 3)


def test_parse_args_needs_a_run_name_and_a_base_model():
    with pytest.raises(SystemExit):
        fw.parse_args([])
    a = fw.parse_args(["--run_name", "r", "--base", "openai/whisper-small"])
    assert (a.language, a.lr, a.batch, a.patience) == ("en", 1e-5, 16, 3)


def test_training_args_choose_checkpoints_on_validation_wer_with_generation():
    a = fw.parse_args(["--run_name", "r", "--base", "b", "--cpu", "--eval_steps", "7"])
    targs = fw.build_training_args(a, "/tmp/unused-run", cuda=False)
    assert targs.metric_for_best_model == "wer" and targs.greater_is_better is False and targs.load_best_model_at_end
    assert targs.predict_with_generate and targs.generation_max_length == 225 and targs.eval_steps == 7
    assert not targs.fp16 and not targs.bf16  # no mixed precision on the CPU


def test_english_finetune_registry_entries():
    for name in ("fastconformer-ctc-en-ft", "parakeet-ctc-en-ft"):
        spec = models.MODELS[name]
        assert spec["family"] == "nemo_ctc" and spec["repo"].endswith(f"{name}/best.nemo")
    for name in ("whisper-small-ug-en-ft", "whisper-small-en-ft"):
        spec = models.MODELS[name]
        assert spec["family"] == "hf_whisper" and spec["language"] == "en" and spec["repo"].endswith(f"{name}/best")


def test_init_wandb_works_with_the_whisper_arguments(monkeypatch):
    # The first full runs failed here: the shared w2v-BERT helper read --effective_batch, which this script does not have.
    import types

    seen = {}
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda config: seen.update(config)))
    a = fw.parse_args(["--run_name", "r", "--base", "b", "--batch", "8", "--accum", "2"])
    fw.init_wandb(a)
    assert seen["effective_batch"] == 16 and seen["script_args"]["base"] == "b" and "git_commit" in seen


def test_english_onnx_registry_entries_download_the_graph_its_weights_and_labels():
    for name, repo in (("fastconformer-ctc-en-onnx", "oluwagbotty/fastconformer-ctc-en-ft-onnx"),
                       ("parakeet-ctc-en-onnx", "oluwagbotty/parakeet-ctc-en-ft-onnx")):
        spec = models.MODELS[name]
        assert spec["family"] == "onnx_nemo_ctc" and spec["repo"] == repo
        assert spec["files"] == models.MODELS["nemo-ctc-onnx"]["files"]  # same layout as the Kinyarwanda export
