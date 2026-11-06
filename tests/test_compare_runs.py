import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import compare_runs as cr


def test_clip_errors_counts_substitutions_deletions_and_lengths():
    err, length = cr.clip_errors(["mu muhanda ni", "a b"], ["mu muhanda", ""], "word")
    assert err.tolist() == [1, 2] and length.tolist() == [3, 2]


def test_clip_errors_characters():
    err, length = cr.clip_errors(["abc"], ["abd"], "char")
    assert err.tolist() == [1] and length.tolist() == [3]


def _arrays(n_speakers=6, per=20, base_rate=0.5, tuned_rate=0.5, seed=0):
    rng = np.random.default_rng(seed)
    speakers = np.repeat([f"s{i}" for i in range(n_speakers)], per)
    n = len(speakers)
    lens = np.full(n, 10)
    return (speakers, rng.binomial(10, base_rate, n), lens, rng.binomial(10, tuned_rate, n), lens)


def test_bootstrap_interval_includes_zero_for_identical_systems():
    sp, be, bl, _, tl = _arrays()
    out = cr.bootstrap_change(sp, be, bl, be.copy(), tl)
    assert out["change"] == 0 and out["low"] <= 0 <= out["high"]


def test_bootstrap_shows_a_clear_improvement():
    sp, be, bl, te, tl = _arrays(base_rate=0.6, tuned_rate=0.2)
    out = cr.bootstrap_change(sp, be, bl, te, tl)
    assert out["change"] < -30 and out["high"] < 0 and out["share_better"] == 100.0


def test_bootstrap_is_repeatable_and_seed_dependent():
    args = _arrays(base_rate=0.5, tuned_rate=0.45)
    assert cr.bootstrap_change(*args, seed=1) == cr.bootstrap_change(*args, seed=1)
    assert cr.bootstrap_change(*args, seed=1) != cr.bootstrap_change(*args, seed=2)


def test_interval_is_wider_when_resampling_speakers_than_a_clip_only_view():
    # one speaker improves a lot, the others do not: speaker resampling must show real uncertainty
    sp = np.repeat(["a", "b", "c"], 30)
    be = np.full(90, 5)
    te = np.concatenate([np.full(30, 1), np.full(60, 5)])
    ln = np.full(90, 10)
    out = cr.bootstrap_change(sp, be, ln, te, ln)
    assert out["high"] - out["low"] > 10 and out["low"] < out["change"] < out["high"]


def _frame(ids, speakers, preds, refs=None, kinds=None):
    n = len(ids)
    return pd.DataFrame({"audio_id": ids, "speaker_id": speakers,
                         "prompt_type": kinds or ["text prompt"] * n,
                         "audio_length": [5.0] * n, "reference": refs or ["mu muhanda ni byiza"] * n,
                         "prediction": preds, "prediction_raw": preds, "loop_fixed": False, "seconds": 1.0})


def test_load_pair_keeps_only_shared_clips_in_the_same_order(tmp_path):
    a = _frame(["c3", "c1", "c2"], ["s"] * 3, ["x"] * 3)
    b = _frame(["c2", "c1", "c9"], ["s"] * 3, ["y"] * 3)
    a.to_csv(tmp_path / "a.csv", index=False)
    b.to_csv(tmp_path / "b.csv", index=False)
    base, tuned = cr.load_pair(tmp_path / "a.csv", tmp_path / "b.csv")
    assert list(base["audio_id"]) == list(tuned["audio_id"]) == ["c1", "c2"]
    assert list(base["prediction"]) == ["x", "x"] and list(tuned["prediction"]) == ["y", "y"]


def test_load_pair_fails_when_no_clips_are_shared(tmp_path):
    _frame(["a"], ["s"], ["x"]).to_csv(tmp_path / "a.csv", index=False)
    _frame(["b"], ["s"], ["x"]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(AssertionError, match="no clips in common"):
        cr.load_pair(tmp_path / "a.csv", tmp_path / "b.csv")


def test_load_pair_fails_when_references_differ_for_the_same_id(tmp_path):
    _frame(["a"], ["s"], ["x"], refs=["one"]).to_csv(tmp_path / "a.csv", index=False)
    _frame(["a"], ["s"], ["x"], refs=["two"]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(AssertionError, match="different references"):
        cr.load_pair(tmp_path / "a.csv", tmp_path / "b.csv")


def test_compare_reports_the_improvement_by_speaker_and_prompt_type(monkeypatch):
    monkeypatch.setattr(cr.data, "load_speaker_metadata",
                        lambda lang: pd.DataFrame({"speaker_id": ["s1", "s2"], "severity": ["Mild", "Severe"]}))
    ids = [f"c{i}" for i in range(8)]
    spk = ["s1"] * 4 + ["s2"] * 4
    kinds = ["text prompt", "picture prompt"] * 4
    base = _frame(ids, spk, ["mu"] * 8, kinds=kinds)                       # 3 of 4 words missing
    tuned = _frame(ids, spk, ["mu muhanda ni byiza"] * 4 + ["mu"] * 4, kinds=kinds)  # speaker s1 fixed
    r = cr.compare(base, tuned, n_boot=200)
    assert r["overall"].loc["WER", "after"] < r["overall"].loc["WER", "before"]
    ps = r["per_speaker"].set_index("speaker")
    assert ps.loc["s1", "change"] < 0 and ps.loc["s2", "change"] == 0
    assert ps.loc["s1", "severity"] == "Mild"
    assert set(r["by_prompt_type"].index) == {"text prompt", "picture prompt"}
    assert r["clips_better_worse"] == (4, 0)
    assert r["bootstrap"]["WER"]["change"] < 0
    assert r["bootstrap_cdli"]["WER"]["change"] < 0 and r["bootstrap_cdli"]["CER"]["change"] < 0
    assert r["bootstrap_cdli"]["utt_WER"]["change"] == -37.5   # utterance WER 0.75 -> 0.375 on average (speaker s1 fixed)
    assert ps.loc["s1", "change_cdli"] < 0 and ps.loc["s2", "change_cdli"] == 0
    assert r["breakdown"].loc["word_del", "before"] == 75.0 and r["breakdown"].loc["word_del", "after"] == 37.5
    assert r["deletions_by_length"].loc["(0, 8]", ("before", "word_del")] == 75.0


def test_error_breakdown_splits_substitutions_deletions_and_insertions():
    out = cr.error_breakdown(["a b c d", "e f"], ["a x c", "e f g"])
    # 6 reference words: one substitution (b), one deletion (d), one insertion (g)
    assert (out["word_sub"], out["word_del"], out["word_ins"]) == (16.7, 16.7, 16.7)
    assert out["pred_per_ref_words"] == round(6 / 6, 3) and out["empty_predictions"] == 0


def test_error_breakdown_counts_empty_predictions_and_a_short_output():
    out = cr.error_breakdown(["a b c d", "e f"], ["", "e"])
    assert out["empty_predictions"] == 1 and out["word_del"] == 83.3 and out["word_ins"] == 0
    assert out["pred_per_ref_words"] == round(1 / 6, 3) and out["char_del"] > 0


def test_deletions_by_length_groups_clips_into_buckets():
    df = pd.DataFrame({"audio_length": [5.0, 6.0, 20.0], "ref": ["a b c d", "a b", "a b c d"], "pred": ["a b", "a b", ""]})
    out = cr.deletions_by_length(df, "ref", "pred")
    assert out.loc["(0, 8]", "clips"] == 2 and out.loc["(0, 8]", "word_del"] == 33.3   # 2 of 6 words deleted
    assert out.loc["(15, 22]", "word_del"] == 100.0
    assert "(8, 15]" not in out.index   # empty buckets are left out


def test_validation_trajectory_prints_each_evaluation(tmp_path, capsys):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"log": [{"step": 250, "eval_wer": 0.47, "eval_cer": 0.2, "eval_loss": 0.7},
                                        {"step": 10, "loss": 2.0}]}))
    cr.print_validation_trajectory(path, tmp_path / "missing.csv", "w2vbert-ky")
    out = capsys.readouterr().out
    assert "step   250" in out and "WER  47.0" in out and "step    10" not in out
