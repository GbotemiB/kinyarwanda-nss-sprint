import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lm_decode
import lm_decode_run as r
import scoring


def test_parse_pairs_reads_name_equals_path():
    assert r.parse_pairs(["cv=a/cv.bin", "mix=b=c.bin"]) == {"cv": "a/cv.bin", "mix": "b=c.bin"}


@pytest.mark.parametrize("bad", [["cv"], ["=a.bin"], ["cv="], ["cv=a", "cv=b"]])
def test_parse_pairs_rejects_bad_or_repeated_items(bad):
    with pytest.raises(AssertionError):
        r.parse_pairs(bad)


def test_each_language_uses_the_normaliser_of_its_cdli_card():
    assert r.normaliser("ky") is scoring.normalise_cdli
    assert r.normaliser("en") is scoring.normalise


def test_tune_indices_pick_one_prompt_type_and_fail_when_there_is_none():
    metas = [{"prompt_type": "text prompt"}, {"prompt_type": "picture prompt"}, {"prompt_type": "picture prompt"}]
    assert r.tune_indices(metas, "picture prompt") == [1, 2]
    with pytest.raises(AssertionError):
        r.tune_indices(metas[:1], "picture prompt")


def test_smoke_results_are_labelled_apart():
    assert r.result_label("fastconformer-ctc-en-ft", "mix", False) == "fastconformer-ctc-en-ft-lm-mix"
    assert r.result_label("fastconformer-ctc-en-ft", "mix", True) == "fastconformer-ctc-en-ft-lm-mix-smoke"


def test_parse_args_needs_a_corpus_for_every_language_model():
    base = ["--language", "en", "--weights", "w.nemo", "--base", "m", "--lm", "cv=cv.bin", "--lm", "mix=mix.bin"]
    with pytest.raises(AssertionError):
        r.parse_args(base + ["--corpus", "cv=cv.txt"])
    a = r.parse_args(base + ["--corpus", "cv=cv.txt", "--corpus", "mix=mix.txt"])
    assert a.lm == {"cv": "cv.bin", "mix": "mix.bin"} and a.tune_on == "picture prompt" and a.n is None


def test_pooled_wer_can_use_the_plain_normaliser():
    # The CDLI-style normaliser joins "isn't" to "isnt"; the plain one splits it into "isn t". Both sides get the same treatment.
    assert lm_decode.pooled_wer(["it isn't"], ["it isnt"]) == 0  # Kinyarwanda default forgives the apostrophe
    assert lm_decode.pooled_wer(["it isn't"], ["it isnt"], scoring.normalise) > 0


def test_tune_passes_the_normaliser_through():
    rows = lm_decode.tune([(0.5, 1.0)], lambda a, b: ["it isnt"], ["it isn't"], scoring.normalise)
    assert rows[0]["WER"] > 0
