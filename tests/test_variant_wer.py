import collections
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import variant_wer as vw


def test_join_pairs_needs_both_forms_often_enough():
    texts = ["mu muhanda", "mumuhanda", "mu muhanda", "mumuhanda", "ni byiza", "ni byiza"]
    assert vw.join_pairs(texts) == {("mu", "muhanda")}          # "nibyiza" is never written as one word
    assert vw.join_pairs(texts, min_count=3) == set()


def test_join_words_joins_left_to_right():
    pairs = {("mu", "muhanda"), ("kugira", "ngo")}
    assert vw.join_words("ndi mu muhanda kugira ngo".split(), pairs) == ["ndi", "mumuhanda", "kugirango"]
    assert vw.join_words(["mu"], pairs) == ["mu"] and vw.join_words([], pairs) == []


def test_similarity():
    assert vw.similarity("pariki", "parike") == 1 - 1 / 6
    assert vw.similarity("abc", "abc") == 1.0
    assert vw.similarity("mu", "muhanda") < 0.6


def test_variant_pairs_counts_similar_substitutions_within_one_sentence():
    groups = [["jya ku pariki", "jya ku parike", "jya ku pariki"], ["pariki nziza", "parike nziza"]]
    pairs = vw.variant_pairs(groups, set(), min_count=3)
    assert pairs == {("parike", "pariki"): 3}
    # a stutter fragment is not similar enough to its word, so it never becomes a variant
    assert vw.variant_pairs([["mu muhanda", "mw muhanda"], ["mu muhanda", "mw muhanda"]], set(), min_count=1) == {}


def test_canonical_map_takes_the_most_frequent_member_of_each_class():
    freq = collections.Counter({"pariki": 5, "parike": 9, "yanjye": 4, "yange": 2, "yanje": 1})
    mapping = vw.canonical_map({("parike", "pariki"): 3, ("yange", "yanjye"): 3, ("yanje", "yanjye"): 4}, freq)
    assert mapping == {"pariki": "parike", "parike": "parike", "yanjye": "yanjye", "yange": "yanjye", "yanje": "yanjye"}


def test_canonicalise_applies_joining_then_the_map():
    out = vw.canonicalise("jya mu muhanda na pariki", {("mu", "muhanda")}, {"pariki": "parike"})
    assert out == "jya mumuhanda na parike"


def test_rules_from_metadata_use_train_text_prompts_only():
    rows = [("train", "text prompt", "p1", "Jya ku pariki."), ("train", "text prompt", "p1", "Jya ku parike"),
            ("train", "text prompt", "p1", "jya ku pariki"), ("train", "picture prompt", "q1", "pariki"),
            ("test", "text prompt", "p1", "jya ku parikk"), ("test", "text prompt", "p1", "jya ku parikk")]
    meta = pd.DataFrame(rows, columns=["split", "prompt_type", "prompt_id", "transcription"])
    join, pairs, mapping = vw.rules_from_metadata(meta, min_count=2)
    assert pairs == {("parike", "pariki"): 2} and mapping["parike"] == "pariki"   # "parikk" (test only) is never learned


def test_wer_skips_empty_references():
    assert vw.wer(["a b", ""], ["a c", "x"]) == 50.0
