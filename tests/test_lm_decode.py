import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lm_decode as ld
import zero_shot


def test_grid_points_lists_every_pair_with_alpha_first():
    assert ld.grid_points([0.5, 1.0], [0, 2]) == [(0.5, 0), (0.5, 2), (1.0, 0), (1.0, 2)]


def test_best_setting_takes_the_lowest_wer_and_the_first_on_a_tie():
    rows = [{"alpha": 0.5, "beta": 0, "WER": 40.0}, {"alpha": 1.0, "beta": 1, "WER": 38.5}, {"alpha": 1.5, "beta": 1, "WER": 38.5}]
    assert ld.best_setting(rows)["alpha"] == 1.0
    with pytest.raises(AssertionError, match="no settings"):
        ld.best_setting([])


def test_pieces_to_labels_keeps_the_tokens_and_adds_the_blank_last():
    labels = ld.pieces_to_labels(["<unk>", "▁mu", "ha"])
    assert labels == ["<unk>", "▁mu", "ha", ""]


def _logprobs(ids, n_labels):
    """Frames that put almost all probability on one id each."""
    frames = np.full((len(ids), n_labels), -10.0, dtype=np.float32)
    for t, i in enumerate(ids):
        frames[t, i] = -0.01
    return frames


def test_greedy_text_merges_repeats_drops_blanks_and_joins_words():
    labels = ld.pieces_to_labels(["<unk>", "▁mu", "▁ha", "ri"])      # ids 0 unk, 1 mu, 2 ha, 3 ri, 4 blank
    lp = _logprobs([1, 1, 4, 2, 3, 3, 4, 3], len(labels))          # mu mu _ ha ri ri _ ri: repeats merge, the blank keeps the second "ri"
    assert ld.greedy_text(lp, labels) == "mu hariri"


def test_greedy_text_drops_unknown_tokens_and_handles_all_blank():
    labels = ld.pieces_to_labels(["<unk>", "▁mu"])
    assert ld.greedy_text(_logprobs([0, 1], 3), labels) == "mu"
    assert ld.greedy_text(_logprobs([2, 2], 3), labels) == ""


def test_unigrams_from_corpus_counts_words_and_applies_the_minimum(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("mu muhanda\nmu ni\nmu muhanda\n", encoding="utf-8")
    assert ld.unigrams_from_corpus(path) == ["mu", "muhanda", "ni"]
    assert ld.unigrams_from_corpus(path, min_count=2) == ["mu", "muhanda"]


def test_pooled_wer_uses_the_cdli_normaliser_and_skips_empty_references():
    # n'abantu and nabantu are the same word after the CDLI-style normaliser
    assert ld.pooled_wer(["n'abantu bose"], ["nabantu bose"]) == 0
    assert ld.pooled_wer(["a b c d", ""], ["a b c x", "zzz"]) == 25.0


def test_tune_scores_every_point_and_checks_the_output_size():
    refs = ["a b c d", "e f"]
    outputs = {(0.5, 0): ["a b c d", "e f"], (1.0, 0): ["a b", "e"]}
    rows = ld.tune([(0.5, 0), (1.0, 0)], lambda a, b: outputs[(a, b)], refs)
    assert [r["WER"] for r in rows] == [0.0, 50.0] and rows[1]["alpha"] == 1.0
    with pytest.raises(AssertionError, match="one text per clip"):
        ld.tune([(0.5, 0)], lambda a, b: ["a"], refs)


def test_result_frame_has_the_columns_of_the_other_result_files():
    meta = {"audio_id": "c1", "speaker_id": "RW002", "prompt_type": "picture prompt", "audio_length": 12.5, "transcription": "mu muhanda"}
    df = ld.result_frame([meta], ["mu muhanda"], seconds=0.2)
    assert list(df.columns) == zero_shot.ROW_COLUMNS
    assert df.loc[0, "reference"] == "mu muhanda" and df.loc[0, "prediction"] == df.loc[0, "prediction_raw"] == "mu muhanda"
    with pytest.raises(AssertionError, match="one text per clip"):
        ld.result_frame([meta], [])


def test_w2v_labels_put_the_blank_and_the_space_in_id_order():
    vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2, "a": 3, "b": 4}
    assert ld.w2v_labels(vocab, "[PAD]") == ["", "[UNK]", " ", "a", "b"]
    with pytest.raises(AssertionError, match="ids"):
        ld.w2v_labels({"[PAD]": 0, "a": 2}, "[PAD]")


def test_greedy_text_works_with_a_character_vocabulary_and_the_blank_first():
    labels = ld.w2v_labels({"[PAD]": 0, "[UNK]": 1, "|": 2, "m": 3, "u": 4}, "[PAD]")
    lp = _logprobs([3, 4, 0, 2, 3, 3, 0, 3, 4, 1, 2], len(labels))     # m u _ | m m _ m u [UNK] |
    assert ld.greedy_text(lp, labels) == "mu mmu"
