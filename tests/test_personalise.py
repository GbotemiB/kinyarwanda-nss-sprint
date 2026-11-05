import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import personalise_w2vbert as pw
import scoring
import train_data


# --- arguments and rules
def test_run_name_is_required():
    with pytest.raises(SystemExit):
        pw.parse_args([])


def test_defaults_are_dev_split_full_model_all_clips():
    a = pw.parse_args(["--run_name", "x"])
    assert a.eval_split == "dev" and a.mode == "full" and a.n_adapt is None and a.final is False
    assert a.base.endswith("w2vbert-ky-ft-3ep/best") and a.base_hub == "oluwagbotty/w2vbert-ky-ft-3ep"


def test_test_split_needs_the_final_flag():
    with pytest.raises(AssertionError, match="final"):
        pw.check_args(pw.parse_args(["--run_name", "x", "--eval_split", "test"]))
    pw.check_args(pw.parse_args(["--run_name", "x", "--eval_split", "test", "--final"]))


def test_dev_split_needs_no_final_flag():
    pw.check_args(pw.parse_args(["--run_name", "x"]))


def test_n_adapt_must_be_positive():
    with pytest.raises(AssertionError, match="positive"):
        pw.check_args(pw.parse_args(["--run_name", "x", "--n_adapt", "0"]))


def test_split_names_match_the_parquet_files():
    assert pw.SPLIT_NAMES == {"dev": "validation", "test": "test"}
    assert "extra" in train_data.SPLIT_FILES and "extra" in train_data.SMOKE_FILES


# --- choosing the adaptation clips
def test_adaptation_indices_all_clips_when_n_is_none():
    assert sorted(pw.adaptation_indices(10, None)) == list(range(10))


def test_adaptation_indices_are_repeatable_and_the_seed_changes_them():
    assert pw.adaptation_indices(50, 10) == pw.adaptation_indices(50, 10)
    assert pw.adaptation_indices(50, 10, seed=1) != pw.adaptation_indices(50, 10, seed=0)


def test_smaller_adaptation_sets_are_subsets_of_larger_ones():
    small, large = pw.adaptation_indices(80, 25), pw.adaptation_indices(80, 50)
    assert set(small) <= set(large) and len(set(large)) == 50


def test_adaptation_indices_never_exceed_the_clips_available():
    assert len(pw.adaptation_indices(5, 50)) == 5


# --- which weights are trained
NAMES = (["wav2vec2_bert.feature_projection.projection.weight"]
         + [f"wav2vec2_bert.encoder.layers.{i}.ffn1.weight" for i in range(24)] + ["lm_head.weight", "lm_head.bias"])


def test_full_mode_trains_everything():
    assert pw.trainable_parameter_names(NAMES, "full", 4, 24) == NAMES


def test_top_mode_trains_the_last_layers_and_the_head_only():
    got = pw.trainable_parameter_names(NAMES, "top", 2, 24)
    assert got == ["wav2vec2_bert.encoder.layers.22.ffn1.weight", "wav2vec2_bert.encoder.layers.23.ffn1.weight",
                   "lm_head.weight", "lm_head.bias"]


def test_top_mode_layer_numbers_do_not_match_by_prefix():
    # layer 2 must not be picked up by a rule for layers 22 and 23, and layer 1 not by layer 12
    assert "wav2vec2_bert.encoder.layers.2.ffn1.weight" not in pw.trainable_parameter_names(NAMES, "top", 2, 24)
    assert "wav2vec2_bert.encoder.layers.1.ffn1.weight" not in pw.trainable_parameter_names(NAMES, "top", 12, 24)


def _tiny_ctc_model():
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC

    cfg = Wav2Vec2BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
                             intermediate_size=32, feature_projection_input_dim=8, conv_depthwise_kernel_size=3)
    return Wav2Vec2BertForCTC(cfg)


def test_freeze_for_mode_on_a_real_model():
    model = _tiny_ctc_model()
    n_all = len(list(model.named_parameters()))
    assert pw.freeze_for_mode(model, "full", 4) == n_all
    assert all(p.requires_grad for p in model.parameters())
    pw.freeze_for_mode(model, "top", 1)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trained and all(n.startswith("lm_head") or ".encoder.layers.2." in "." + n for n in trained)
    assert any(n.startswith("lm_head") for n in trained)
    assert not any(".encoder.layers.0." in "." + n for n in trained)


# --- scoring and comparison
def _frame(refs, preds, kinds=None):
    n = len(refs)
    return pd.DataFrame({"audio_id": [f"a{i}" for i in range(n)], "speaker_id": ["s1"] * n,
                         "prompt_type": kinds or ["text prompt"] * n, "reference": refs, "prediction": preds,
                         "prediction_raw": preds, "seconds": [1.0] * n})


def test_speaker_metrics_use_the_cdli_normaliser_and_split_by_prompt_type():
    frame = scoring.prepare(_frame(["n'abantu bose", "mu muhanda", "a b c d"], ["nabantu bose", "mu muhanda", "x y z w"],
                                   ["text prompt", "text prompt", "picture prompt"]))
    m = pw.speaker_metrics(frame)
    assert m["utts"] == 3 and m["utts_text"] == 2 and m["utts_picture"] == 1
    assert m["WER_cdli_text"] == 0.0  # the missing apostrophe is forgiven
    assert m["WER_cdli_picture"] == 100.0
    assert m["utt_WER_cdli"] == round(100 / 3, 1)


def _summary():
    rows = []
    for spk, (b, a) in {"s1": (50.0, 40.0), "s2": (30.0, 35.0)}.items():
        rows.append({"speaker_id": spk, "phase": "before", "WER_cdli": b, "CER_cdli": b / 4, "utt_WER_cdli": b})
        rows.append({"speaker_id": spk, "phase": "after", "WER_cdli": a, "CER_cdli": a / 4, "utt_WER_cdli": a})
    return pd.DataFrame(rows)


def test_compare_is_after_minus_before_so_negative_is_better():
    change = pw.compare(_summary())
    assert change.loc["s1", "WER_cdli"] == -10.0 and change.loc["s2", "WER_cdli"] == 5.0


def test_print_comparison_reports_speakers_improved(capsys):
    pw.print_comparison(_summary())
    out = capsys.readouterr().out
    assert "Speakers improved on WER_cdli: 1 of 2" in out and "Speaker-averaged change" in out


# --- training setup and data helpers
def test_training_args_save_nothing_and_never_evaluate_during_training(tmp_path):
    a = pw.parse_args(["--run_name", "x", "--cpu", "--epochs", "3", "--lr", "2e-5", "--batch", "2", "--accum", "3"])
    t = pw.build_training_args(a, tmp_path, fp16=False)
    assert t.save_strategy == "no" and t.eval_strategy == "no" and t.report_to == []
    assert t.learning_rate == 2e-5 and t.num_train_epochs == 3
    assert t.per_device_train_batch_size * t.gradient_accumulation_steps == 6


def test_filter_speaker_strips_trailing_spaces():
    from datasets import Dataset

    ds = Dataset.from_dict({"speaker_id": ["RW001 ", "RW002", "RW001"], "x": [1, 2, 3]})
    assert train_data.filter_speaker(ds, "RW001")["x"] == [1, 3]
