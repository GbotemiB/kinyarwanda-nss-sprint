import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import engine
import lm_decode


def _logprobs(token_ids, n_labels, prob=0.9):
    """Frames with one confident token each (log probabilities)."""
    lp = np.full((len(token_ids), n_labels), np.log((1 - prob) / (n_labels - 1)), dtype=np.float32)
    for i, t in enumerate(token_ids):
        lp[i, t] = np.log(prob)
    return lp


def test_words_with_confidence_matches_greedy_text_for_sentencepiece_labels():
    labels = ["▁mu", "▁ra", "ho", "<unk>", ""]  # NeMo style: word marks, blank last
    ids = [0, 4, 0, 1, 1, 2, 3, 4]
    lp = _logprobs(ids, len(labels))
    lp[5, 2] = np.log(0.3)  # "ho" is unsure
    words = engine.words_with_confidence(lp, labels)
    assert " ".join(w["word"] for w in words) == lm_decode.greedy_text(lp, labels) == "mu mu raho"
    assert [w["confidence"] for w in words] == [0.9, 0.9, 0.3]  # a word is as sure as its least sure piece


def test_words_with_confidence_handles_space_labels_and_empty_output():
    labels = ["", " ", "a", "b"]  # w2v-BERT style: blank first, space as the word delimiter
    lp = _logprobs([2, 0, 2, 1, 3], len(labels))
    assert [w["word"] for w in engine.words_with_confidence(lp, labels)] == ["aa", "b"]
    assert engine.words_with_confidence(_logprobs([0, 0], len(labels)), labels) == []


def test_to_mono_16k_mixes_channels_and_resamples():
    stereo = np.stack([np.ones(800), np.zeros(800)], axis=1)
    out = engine.to_mono_16k(stereo, 8000)
    assert out.dtype == np.float32 and len(out) == 1600 and np.allclose(out, 0.5)
    assert len(engine.to_mono_16k(np.zeros(160), 16000)) == 160


def test_phrase_list_finds_the_intended_phrase_despite_stutter_repetitions():
    phrases = engine.PhraseList(pd.DataFrame({"phrase": ["Murakoze.", "Nkeneye muganga.", "Amazi", "Amagi"],
                                              "meaning": ["Thank you.", "I need a doctor.", "water", "eggs"]}))
    top = phrases.closest("nke nke nkeneye mugaga", k=2)
    assert top[0]["phrase"] == "Nkeneye muganga." and top[0]["meaning"] == "I need a doctor." and top[0]["similarity"] > 0.8
    assert len(top) == 2 and top[0]["similarity"] >= top[1]["similarity"]
    assert phrases.closest("", k=3) == [] and engine.PhraseList(pd.DataFrame(columns=["phrase", "meaning"])).closest("amazi") == []


def test_phrase_list_load_skips_missing_groups(tmp_path, monkeypatch):
    (tmp_path / "ky_everyday.csv").write_text("phrase,meaning,topic,source\nMuraho.,Hello.,Basics,wikivoyage\n", encoding="utf-8")
    monkeypatch.setattr(engine, "PHRASE_FILES", {"everyday": tmp_path / "{language}_everyday.csv", "cdli": tmp_path / "{language}_cdli.csv"})
    assert engine.PhraseList.load("ky", ["everyday", "cdli"]).phrases == ["Muraho."]


def test_engine_recognise_returns_verbatim_fluent_words_and_phrases(monkeypatch):
    labels = ["▁mu", "▁muhanda", ""]

    class FakeModel:
        def __init__(self):
            self.labels = labels

        def logprobs(self, audio):
            assert audio.dtype == np.float32
            return _logprobs([0, 2, 0, 2, 1], len(labels))

    monkeypatch.setattr(engine.models, "load_model", lambda name, num_threads, device: FakeModel())
    e = engine.Engine()
    e._phrases[("ky", ("everyday",))] = engine.PhraseList(pd.DataFrame({"phrase": ["mu muhanda"], "meaning": ["on the road"]}))
    out = e.recognise(np.zeros(16000), 16000, "ky")
    assert out["verbatim"] == "mu mu muhanda" and out["fluent"] == "mu muhanda"
    assert [w["word"] for w in out["words"]] == ["mu", "mu", "muhanda"] and out["phrases"][0]["phrase"] == "mu muhanda"


def test_available_groups_lists_only_groups_with_a_file(tmp_path, monkeypatch):
    (tmp_path / "ky_everyday.csv").write_text("phrase,meaning\nmuraho,hello\n")
    monkeypatch.setattr(engine, "PHRASE_FILES", {"everyday": tmp_path / "{language}_everyday.csv",
                                                 "cdli": tmp_path / "{language}_cdli.csv"})
    assert engine.available_groups() == ["everyday"]
    (tmp_path / "en_cdli.csv").write_text("phrase,meaning\nhello,\n")
    assert engine.available_groups() == ["everyday", "cdli"]  # one language is enough
