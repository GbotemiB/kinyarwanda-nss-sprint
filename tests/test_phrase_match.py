import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import phrase_match as pm


def test_text_prompts_only_drops_picture_prompts():
    df = pd.DataFrame({"prompt_type": ["text prompt", "picture prompt", "text prompt"], "x": [1, 2, 3]})
    assert list(pm.text_prompts_only(df)["x"]) == [1, 3]


def test_fluent_removes_whole_word_repetitions():
    assert pm.fluent("mu mu mu gihe") == "mu gihe"
    assert pm.fluent("inka inka zarashotse zarashotse zikuka") == "inka zarashotse zikuka"


def test_fluent_removes_part_word_stutters_but_keeps_short_real_words():
    assert pm.fluent("nyo nyohereza") == "nyohereza"
    assert pm.fluent("mu muhanda") == "mu muhanda"  # "mu" is a real word, not a stutter


def test_fluent_handles_punctuation_and_case():
    assert pm.fluent("Twishyura imisoro buri buri kwezi.") == "twishyura imisoro buri kwezi"


TRAIN = pd.DataFrame({
    "prompt_id": ["P1", "P1", "P1", "P2", "P2"],
    "transcription": ["Twishyura imisoro buri buri kwezi", "Twishyura imisoro buri kwezi",
                      "twishyura imisoro buri kwezi.", "Buri cyumweru tujya gusenga", ""],
})


def test_build_bank_uses_unique_fluent_variants_and_most_common_canonical():
    texts, prompt_ids, canonical = pm.build_bank(TRAIN)
    assert sorted(set(prompt_ids)) == ["P1", "P2"]
    assert "" not in texts
    assert canonical["P1"] == "twishyura imisoro buri kwezi"
    assert canonical["P2"] == "buri cyumweru tujya gusenga"
    assert len(texts) == len(set(zip(texts, prompt_ids)))  # no duplicate bank entries


def test_match_finds_the_closest_prompt_despite_errors():
    texts, prompt_ids, _ = pm.build_bank(TRAIN)
    pid, sim, top = pm.match("twishyura misoro buri kwezi", texts, prompt_ids)
    assert pid == "P1" and 0.8 < sim < 1.0
    assert top[0] == "P1" and set(top) == {"P1", "P2"}


def test_match_exact_text_has_similarity_one():
    texts, prompt_ids, _ = pm.build_bank(TRAIN)
    assert pm.match("buri cyumweru tujya gusenga", texts, prompt_ids)[:2] == ("P2", 1.0)


def _eval_frame():
    # 1: close to P1 and right. 2: an exact P2 match, but the clip is really P1 (wrong).
    # 3: P2 with a missed word (similarity about 0.78) and right.
    return pd.DataFrame({
        "prediction": ["twishyura misoro buri kwezi", "buri cyumweru tujya gusenga", "buri cyumweru gusenga"],
        "reference": ["Twishyura imisoro buri buri kwezi", "Twishyura imisoro buri kwezi",
                      "Buri cyumweru tujya gusenga"],
        "prompt_id": ["P1", "P1", "P2"]})


def test_evaluate_and_summarise_counts_accuracy_and_improves_wer():
    texts, prompt_ids, canonical = pm.build_bank(TRAIN)
    ev = pm.evaluate(_eval_frame(), texts, prompt_ids, canonical, "raw")
    assert list(ev["top1_ok"]) == [True, False, True]
    s = pm.summarise(ev)
    assert s["top1_acc"] == pytest.approx(66.7, abs=0.1)
    assert s["top5_acc"] == 100.0
    assert s["WER_after"] < s["WER_before"]


def test_summarise_coverage_drops_as_threshold_rises():
    texts, prompt_ids, canonical = pm.build_bank(TRAIN)
    s = pm.summarise(pm.evaluate(_eval_frame(), texts, prompt_ids, canonical, "raw"))
    assert s["coverage@0.7"] == 100.0
    assert s["acc@0.7"] == pytest.approx(66.7, abs=0.1)
    assert s["coverage@0.9"] == pytest.approx(66.7, abs=0.1)  # the 0.78 clip is dropped
    assert s["acc@0.9"] == 50.0  # of the two clips left, one is right


def test_fluent_query_variant_removes_repetitions_before_matching():
    texts, prompt_ids, canonical = pm.build_bank(TRAIN)
    df = pd.DataFrame({"prediction": ["twishyura twishyura imisoro buri buri kwezi"],
                       "reference": ["Twishyura imisoro buri kwezi"], "prompt_id": ["P1"]})
    ev = pm.evaluate(df, texts, prompt_ids, canonical, "fluent")
    assert ev["similarity"].iloc[0] == 1.0
