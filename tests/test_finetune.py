import sys
from pathlib import Path

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import finetune_w2vbert as ft
import train_data as td


# --- label cleaning
def test_clean_label_lowercases_and_keeps_stutter_repetitions():
    assert td.clean_label("Mu mu mu MWAKA") == "mu mu mu mwaka"


def test_clean_label_turns_punctuation_into_spaces_and_keeps_apostrophes():
    assert td.clean_label("Ya,ba. Ibyo by'abahanzi?") == "ya ba ibyo by'abahanzi"


def test_clean_label_maps_curly_apostrophes_and_drops_accents_and_digits():
    assert td.clean_label("by’abahanzi café 2024") == "by'abahanzi cafe"


def test_clean_label_only_returns_characters_the_model_can_output():
    out = td.clean_label("Aha! (12) é à = ok")
    assert set(out) <= td.VOCAB_CHARS


def test_clean_label_empty_for_text_with_no_usable_characters():
    assert td.clean_label("... 123 ?!") == ""


# --- speaker rule
def test_check_no_overlap_passes_for_disjoint_speakers():
    td.check_no_overlap({"RW001", "RW002"}, {"test": {"RW010"}, "dev": {"RW011"}})


def test_check_no_overlap_fails_and_names_the_speaker():
    with pytest.raises(AssertionError, match="RW002"):
        td.check_no_overlap({"RW001", "RW002"}, {"test": {"RW002"}})


# --- batching
def test_pad_labels_pads_with_minus_100():
    out = td.pad_labels([[1, 2, 3], [4]])
    assert out.tolist() == [[1, 2, 3], [4, -100, -100]]
    assert out.dtype == torch.long


def test_collator_pads_audio_and_labels():
    from transformers import SeamlessM4TFeatureExtractor

    batch = td.CtcCollator(SeamlessM4TFeatureExtractor())([
        {"audio": np.random.randn(16000).astype(np.float32), "labels": [1, 2, 3]},
        {"audio": np.random.randn(32000).astype(np.float32), "labels": [4, 5]}])
    assert batch["input_features"].shape[0] == 2 and batch["input_features"].shape[2] == 160
    assert batch["attention_mask"].shape == batch["input_features"].shape[:2]
    assert batch["attention_mask"][0].sum() < batch["attention_mask"][1].sum()  # the short clip has padding
    assert batch["labels"].tolist() == [[1, 2, 3], [4, 5, -100]]


# --- metrics
class FakeTokenizer:
    pad_token_id = 0
    chars = {1: "a", 2: "b", 3: " "}

    def batch_decode(self, ids, group_tokens=True):
        out = []
        for row in ids:
            text, prev = "", None
            for i in row:
                i = int(i)
                if i == 0 or (group_tokens and i == prev):
                    prev = i
                    continue
                text += self.chars[i]
                prev = i
            out.append(text)
        return out


def test_decode_ids_collapses_repeats_and_drops_blanks():
    logits = np.zeros((1, 6, 4))
    for t, i in enumerate([1, 1, 0, 1, 2, 2]):  # a a blank a b b -> "aab"
        logits[0, t, i] = 5.0
    assert ft.decode_ids(logits, FakeTokenizer()) == ["aab"]


def test_decode_ids_treats_minus_100_padding_as_blank():
    logits = np.full((1, 3, 4), -100.0)
    logits[0, 0, 1] = 5.0
    assert ft.decode_ids(logits, FakeTokenizer()) == ["a"]


def test_word_char_error_perfect_and_wrong():
    assert ft.word_char_error(["mu muhanda"], ["mu muhanda"]) == {"wer": 0.0, "cer": 0.0}
    assert ft.word_char_error(["xx"], ["mu muhanda"])["wer"] == 1.0


def test_word_char_error_skips_empty_references():
    assert ft.word_char_error(["xx", "ab"], ["", "ab"])["wer"] == 0.0


def test_compute_metrics_uses_ignore_index_padding_in_labels():
    class P:
        predictions = np.zeros((1, 3, 4))
        label_ids = np.array([[1, 2, -100]])

    P.predictions[0, 0, 1] = P.predictions[0, 1, 2] = P.predictions[0, 2, 0] = 5.0
    out = ft.make_compute_metrics(FakeTokenizer())(P)
    assert out["wer"] == 0.0 and out["cer"] == 0.0


# --- training setup
def test_build_training_args_selects_best_by_validation_wer(tmp_path):
    a = ft.parse_args(["--cpu", "--eval_steps", "10"])
    t = ft.build_training_args(a, tmp_path, fp16=False)
    assert t.metric_for_best_model == "wer" and t.greater_is_better is False
    assert t.load_best_model_at_end and t.save_steps == t.eval_steps == 10
    assert t.gradient_accumulation_steps * t.per_device_train_batch_size == 16


def test_hub_push_is_off_by_default(tmp_path):
    a = ft.parse_args(["--cpu"])
    assert a.hub_model_id is None and ft.hub_args(a) == {}
    assert ft.build_training_args(a, tmp_path, fp16=False).push_to_hub is False


def test_hub_args_are_private_and_push_checkpoints_when_a_repo_is_given(tmp_path):
    a = ft.parse_args(["--cpu", "--hub_model_id", "someone/w2vbert-ky-ft"])
    assert ft.hub_args(a) == {"push_to_hub": True, "hub_model_id": "someone/w2vbert-ky-ft",
                              "hub_strategy": "checkpoint", "hub_private_repo": True}
    t = ft.build_training_args(a, tmp_path, fp16=False)
    assert t.push_to_hub is True and t.hub_model_id == "someone/w2vbert-ky-ft"
    assert t.hub_strategy == "checkpoint" and t.hub_private_repo is True


def test_check_weights_file_accepts_standard_names(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    assert ft.check_weights_file(tmp_path) is True


def test_check_weights_file_accepts_a_shard_index(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    assert ft.check_weights_file(tmp_path) is True


def test_check_weights_file_warns_for_a_shard_without_index(tmp_path, capsys):
    (tmp_path / "model-001.safetensors").write_bytes(b"x")
    assert ft.check_weights_file(tmp_path) is False
    assert "model-001.safetensors" in capsys.readouterr().out


# --- two GPUs
def test_world_size_reads_torchrun_variable(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert ft.world_size() == 1
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert ft.world_size() == 2


def test_resolve_accum_keeps_the_effective_batch_on_one_and_two_gpus():
    a = ft.parse_args(["--batch", "4"])
    assert ft.resolve_accum(a, world=1) == 4
    assert ft.resolve_accum(a, world=2) == 2


def test_resolve_accum_explicit_value_wins():
    a = ft.parse_args(["--accum", "3"])
    assert ft.resolve_accum(a, world=2) == 3


def test_resolve_accum_rejects_a_batch_that_does_not_divide():
    a = ft.parse_args(["--batch", "3"])
    with pytest.raises(AssertionError, match="multiple"):
        ft.resolve_accum(a, world=2)


def test_training_args_allow_unused_parameters_for_ddp(tmp_path):
    t = ft.build_training_args(ft.parse_args(["--cpu"]), tmp_path, fp16=False)
    assert t.ddp_find_unused_parameters is True and t.gradient_checkpointing is True


def test_training_args_use_the_torchrun_world_size(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "world_size", lambda: 2)  # the real WORLD_SIZE variable would start distributed mode
    t = ft.build_training_args(ft.parse_args(["--cpu"]), tmp_path, fp16=False)
    assert t.gradient_accumulation_steps == 2 and t.per_device_train_batch_size == 4


class FakeTrainer:
    def __init__(self, main):
        self.main, self.predicted = main, False

    def predict(self, dataset):
        self.predicted = True
        return object()

    def is_world_process_zero(self):
        return self.main


def test_evaluate_test_predicts_on_every_process_but_only_the_main_one_reports(monkeypatch):
    monkeypatch.setattr(td, "load_split", lambda *a, **k: object())
    monkeypatch.setattr(td, "SpeechDataset", lambda *a, **k: None)
    trainer = FakeTrainer(main=False)
    processor = type("P", (), {"tokenizer": None})()
    assert ft.evaluate_test(trainer, processor, ft.parse_args(["--smoke"]), "x") is None
    assert trainer.predicted is True  # a worker process stops after predict (it has no `out.metrics` use)


# --- resume from the Hub
def test_find_resume_checkpoint_none_for_an_empty_folder(tmp_path):
    assert ft.find_resume_checkpoint(tmp_path) is None


def test_find_resume_checkpoint_uses_the_hub_copy_when_there_is_no_local_checkpoint(tmp_path):
    (tmp_path / "last-checkpoint").mkdir()
    assert ft.find_resume_checkpoint(tmp_path) == str(tmp_path / "last-checkpoint")


def test_find_resume_checkpoint_prefers_the_newest_local_checkpoint(tmp_path):
    (tmp_path / "last-checkpoint").mkdir()
    (tmp_path / "checkpoint-5").mkdir()
    (tmp_path / "checkpoint-10").mkdir()
    assert ft.find_resume_checkpoint(tmp_path) == str(tmp_path / "checkpoint-10")


def test_fetch_skips_the_download_when_a_local_checkpoint_exists(tmp_path, monkeypatch):
    import huggingface_hub

    (tmp_path / "checkpoint-5").mkdir()

    def boom(*a, **k):
        raise AssertionError("must not download")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert ft.fetch_last_checkpoint("u/r", tmp_path) is False


def test_fetch_downloads_last_checkpoint_into_the_run_folder(tmp_path, monkeypatch):
    import huggingface_hub

    def fake(repo_id, allow_patterns, local_dir):
        assert repo_id == "u/r" and allow_patterns == ["last-checkpoint/*"] and local_dir == str(tmp_path)
        (tmp_path / "last-checkpoint").mkdir()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    assert ft.fetch_last_checkpoint("u/r", tmp_path) is True
    assert ft.find_resume_checkpoint(tmp_path) == str(tmp_path / "last-checkpoint")


def test_fetch_returns_false_when_the_repo_has_no_last_checkpoint(tmp_path, monkeypatch, capsys):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: None)
    assert ft.fetch_last_checkpoint("u/r", tmp_path) is False
    assert "no last-checkpoint" in capsys.readouterr().out


def test_fetch_returns_false_when_the_repo_does_not_exist(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import RepositoryNotFoundError

    def missing(*a, **k):
        raise RepositoryNotFoundError("not found", response=MagicMock())

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert ft.fetch_last_checkpoint("u/r", tmp_path) is False


def test_default_arguments_match_the_plan():
    a = ft.parse_args([])
    assert a.run_name == "w2vbert-ky-ft" and a.lr == 2e-5 and a.epochs == 5 and a.eval_test is False
    assert a.effective_batch == 16 and a.accum is None and a.fetch_only is False


def test_tokenizer_round_trip_with_the_real_model_if_it_is_cached():
    from transformers import AutoProcessor

    try:
        tok = AutoProcessor.from_pretrained(ft.BASE_MODEL, local_files_only=True).tokenizer
    except Exception:
        pytest.skip("model not in the local cache")
    text = td.clean_label("Twishyura imisoro buri buri kwezi, by'abahanzi.")
    ids = tok(text).input_ids
    assert tok.pad_token_id not in ids
    assert tok.decode(ids, group_tokens=False) == text
