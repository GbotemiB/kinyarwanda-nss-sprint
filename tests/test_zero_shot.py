import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config
import data
import scoring
import zero_shot


def _frame(refs, preds, raws=None, speakers=None, severities=None):
    n = len(refs)
    return pd.DataFrame({
        "audio_id": [f"a{i}" for i in range(n)],
        "speaker_id": speakers or ["s1"] * n,
        "severity": severities or ["Mild"] * n,
        "reference": refs, "prediction": preds, "prediction_raw": raws or preds,
        "seconds": [1.0] * n})


# --- scoring
def test_normalise_ignores_case_and_punctuation():
    assert scoring.normalise("Mwaramutse, Rwanda!") == scoring.normalise("mwaramutse rwanda")


def test_perfect_prediction_scores_zero():
    df = scoring.prepare(_frame(["mu muhanda", "ni byiza"], ["mu muhanda", "ni byiza"]))
    s = scoring.score(df)
    assert s["WER"] == 0 and s["CER"] == 0 and s["utt_WER"] == 0 and s["loops"] == 0


def test_empty_prediction_counts_as_full_error():
    df = scoring.prepare(_frame(["mu muhanda"], [""]))
    assert scoring.score(df)["WER"] == 100.0


def test_cer_nospace_ignores_word_splitting_but_cer_does_not():
    df = scoring.prepare(_frame(["buri kwezi"], ["burikwezi"]))
    s = scoring.score(df)
    assert s["CER_nospace"] == 0
    assert s["CER"] > 0


def test_cer_nospace_is_zero_for_a_perfect_prediction():
    df = scoring.prepare(_frame(["mu muhanda", "ni byiza"], ["mu muhanda", "ni byiza"]))
    assert scoring.score(df)["CER_nospace"] == 0


def test_cer_nospace_counts_empty_prediction_as_full_error():
    df = scoring.prepare(_frame(["mu muhanda"], [""]))
    assert scoring.score(df)["CER_nospace"] == 100.0


def test_cer_nospace_counts_a_real_character_error():
    # "abcdefgh" against "abcdefxh": 1 substitution in 8 characters, however the spaces fall
    df = scoring.prepare(_frame(["abcd efgh"], ["abcdef xh"]))
    assert scoring.score(df)["CER_nospace"] == 12.5


def test_normalise_cdli_joins_the_elision_apostrophe():
    assert scoring.normalise_cdli("n'abantu") == "nabantu"
    assert scoring.normalise("n'abantu") == "n abantu"  # the plain Whisper normaliser splits it


def test_normalise_cdli_unifies_apostrophe_glyphs():
    assert (scoring.normalise_cdli("by\u2019abahanzi") == scoring.normalise_cdli("by'abahanzi")
            == scoring.normalise_cdli("by`abahanzi") == "byabahanzi")


def test_cdli_scores_forgive_a_missing_apostrophe_but_the_plain_scores_do_not():
    df = scoring.prepare(_frame(["n'abantu bose"], ["nabantu bose"]))
    s = scoring.score(df)
    assert s["WER_cdli"] == 0 and s["utt_WER_cdli"] == 0 and s["raw_WER_cdli"] == 0
    assert s["WER"] > 0


def test_cdli_scores_use_the_plain_greedy_text_for_the_raw_columns():
    looped = "onori, " * 40
    df = scoring.prepare(_frame(["a b c"], ["a b c"], raws=[looped]))
    s = scoring.score(df)
    assert s["WER_cdli"] == 0 and s["raw_WER_cdli"] > 0
    assert s["raw_utt_WER_cdli"] == 100.0  # capped at 1.0 per utterance, shown in percent


def test_by_severity_can_use_the_cdli_column():
    df = scoring.prepare(_frame(["n'a b"], ["na b"], speakers=["s1"]))
    assert scoring.by_severity(df)["Mild"] > 0
    assert scoring.by_severity(df, "utt_wer_c")["Mild"] == 0


def test_utterance_wer_is_capped_at_one():
    df = scoring.prepare(_frame(["a"], ["x y z w v"]))
    assert df["utt_wer"].iloc[0] == 1.0


def test_empty_references_are_dropped():
    df = scoring.prepare(_frame(["", "ni byiza"], ["x", "ni byiza"]))
    assert len(df) == 1


def test_loops_are_counted_on_the_raw_text():
    looped = "onori, " * 40
    df = scoring.prepare(_frame(["a b c"], ["a b c"], raws=[looped]))
    s = scoring.score(df)
    assert s["loops"] == 1
    assert s["WER"] == 0  # the fixed text is perfect
    assert s["raw_WER"] > 0


def test_by_severity_averages_per_speaker_first():
    # speaker s1 has 3 clips with error 1.0, speaker s2 has 1 clip with error 0. Mean of speakers = 50.
    df = scoring.prepare(_frame(["a"] * 4, ["x", "x", "x", "a"], speakers=["s1", "s1", "s1", "s2"]))
    assert scoring.by_severity(df)["Mild"] == 50.0


def test_by_prompt_type_scores_each_type_separately():
    frame = _frame(["mu muhanda", "ni byiza", "a b c d"], ["mu muhanda", "ni byiza", "x y z w"])
    frame["prompt_type"] = ["text prompt", "text prompt", "picture prompt"]
    out = scoring.by_prompt_type(scoring.prepare(frame))
    assert out.loc["text prompt", "WER"] == 0 and out.loc["text prompt", "utts"] == 2
    assert out.loc["picture prompt", "WER"] == 100.0 and out.loc["picture prompt", "utts"] == 1


# --- data selection
def _groups():
    # 3 speakers; each has 20 picture-prompt rows and 10 text-prompt rows (a 2:1 mix, like the real test set)
    return [f"{spk}|{kind}" for spk in ["a", "b", "c"] for kind in ["picture"] * 20 + ["text"] * 10]


def test_choose_rows_all_when_n_is_none():
    assert data.choose_rows(["a", "b", "a"], None) == [0, 1, 2]


def test_choose_rows_returns_n_distinct_sorted_rows():
    chosen = data.choose_rows(_groups(), 30)
    assert len(chosen) == len(set(chosen)) == 30
    assert chosen == sorted(chosen)


def test_choose_rows_covers_every_group_with_its_floor_or_ceiling_share():
    import math

    groups = _groups()
    chosen = [groups[i] for i in data.choose_rows(groups, 30)]
    for g in set(groups):
        share = 30 * groups.count(g) / len(groups)  # 6.67 for picture, 3.33 for text
        assert math.floor(share) <= chosen.count(g) <= math.ceil(share), g
    assert sum(g.endswith("picture") for g in chosen) in {20, 21}  # the 2:1 mix is kept


def test_choose_rows_is_repeatable_and_the_seed_changes_the_choice():
    groups = _groups()
    assert data.choose_rows(groups, 30) == data.choose_rows(groups, 30)
    assert data.choose_rows(groups, 30, seed=1) != data.choose_rows(groups, 30, seed=0)


def test_choose_rows_with_n_larger_than_rows_returns_all():
    assert data.choose_rows(["a|x", "b|x"], 10) == [0, 1]


# --- resume and summary
def test_result_label_keeps_fp32_runs_apart():
    assert zero_shot.result_label("whisper-ky-cdli", False) == "whisper-ky-cdli"
    assert zero_shot.result_label("whisper-ky-cdli", True) == "whisper-ky-cdli-fp32"



META = {"audio_id": "a1", "speaker_id": "RW002", "prompt_type": "picture", "audio_length": 3.0,
        "transcription": "mu muhanda"}


def test_rows_are_appended_and_read_back(tmp_path):
    path = tmp_path / "m.csv"
    assert len(zero_shot.read_done(path)) == 0
    zero_shot.append_row(path, zero_shot.make_row(META, "mu muhanda", "mu muhanda", False, 0.5))
    zero_shot.append_row(path, zero_shot.make_row({**META, "audio_id": "a2"}, "", "", True, 0.4))
    done = zero_shot.read_done(path)
    assert list(done["audio_id"]) == ["a1", "a2"]
    assert done["prediction"].iloc[1] == ""  # an empty prediction stays an empty string, not NaN


def test_update_summary_replaces_same_model_and_clips(tmp_path):
    path = tmp_path / "s.csv"
    zero_shot.update_summary(path, {"model": "m1", "clips": 50, "WER": 40.0})
    zero_shot.update_summary(path, {"model": "m2", "clips": 50, "WER": 30.0})
    zero_shot.update_summary(path, {"model": "m1", "clips": 50, "WER": 35.0})
    df = pd.read_csv(path)
    assert len(df) == 2
    assert df.loc[df["model"] == "m1", "WER"].iloc[0] == 35.0


# --- platform config
def test_detect_platform_values(monkeypatch):
    for var in ["KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG", "COLAB_GPU"]:
        monkeypatch.delenv(var, raising=False)
    assert config.detect_platform() == "local"
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    assert config.detect_platform() == "colab"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert config.detect_platform() == "kaggle"


def test_get_secret_reads_environment_and_returns_none_when_missing(monkeypatch):
    monkeypatch.setenv("MY_SECRET", "abc")
    assert config.get_secret("MY_SECRET") == "abc"
    monkeypatch.delenv("MY_SECRET")
    assert config.get_secret("MY_SECRET") is None


def test_runs_dir_on_kaggle_is_the_uncapped_temp_folder(monkeypatch):
    monkeypatch.setattr(config, "PLATFORM", "kaggle")
    assert config._runs_dir() == Path("/kaggle/temp/runs")
    assert config._results_dir() == Path("/kaggle/working/results")  # results stay in the saved output folder


def test_output_paths_keep_the_languages_apart():
    ky_dir, ky_sum = zero_shot.output_paths("ky")
    en_dir, en_sum = zero_shot.output_paths("en")
    assert (ky_dir, ky_sum) == (zero_shot.OUT_DIR, zero_shot.SUMMARY_CSV)
    assert en_dir.name == "zero_shot_en" and en_sum.name == "zero_shot_en_summary.csv"


def test_raw_utterance_wer_scores_the_plain_greedy_text():
    df = pd.DataFrame({"audio_id": ["a", "b"], "speaker_id": "s", "prompt_type": "text prompt", "audio_length": 1.0,
                       "reference": ["the cat sat", "a dog"], "prediction": ["the cat sat", "a dog"],
                       "prediction_raw": ["the cat", "a dog a dog a dog"], "loop_fixed": [False, True], "seconds": 0.1})
    s = scoring.score(scoring.prepare(df))
    assert s["utt_WER"] == 0.0 and s["raw_utt_WER"] == round((1 / 3 + 1.0) / 2 * 100, 1)


def test_utterance_cer_is_averaged_per_clip_and_capped_at_one():
    # Clip 1: 1 wrong letter of 4 (0.25). Clip 2: 9 letters against 1 (capped at 1.0). Average 0.625; pooled CER is lower,
    # because the long first reference dominates the pooled count.
    df = scoring.prepare(_frame(["abcd", "a"], ["abxd", "xyz wvu q"]))
    assert list(df["utt_cer"]) == [0.25, 1.0]
    s = scoring.score(df)
    assert s["utt_CER"] == 62.5 and s["CER"] != s["utt_CER"]


def test_perfect_prediction_has_zero_utterance_cer_in_both_normalisers():
    s = scoring.score(scoring.prepare(_frame(["n'abantu bose"], ["n'abantu bose"])))
    assert s["utt_CER"] == 0 and s["utt_CER_cdli"] == 0


def test_cdli_utterance_cer_forgives_the_elision_apostrophe():
    s = scoring.score(scoring.prepare(_frame(["n'abantu"], ["nabantu"])))
    assert s["utt_CER_cdli"] == 0 and s["utt_CER"] > 0


def test_by_severity_can_average_utterance_cer_per_speaker_first():
    # Speaker s1 has two perfect clips, s2 one clip with 1 of 4 letters wrong: speaker average (0 + 0.25) / 2, not the clip average.
    df = scoring.prepare(_frame(["abcd", "abcd", "abcd"], ["abcd", "abcd", "abxd"], speakers=["s1", "s1", "s2"]))
    assert scoring.by_severity(df, "utt_cer")["Mild"] == 12.5


def test_summary_row_has_cer_per_prompt_type():
    frame = _frame(["a b", "c d"], ["a b", "c x"])
    frame["prompt_type"] = ["text prompt", "picture prompt"]
    df = scoring.prepare(frame)
    row = zero_shot.make_summary("m", df, scoring.by_prompt_type(df), "cpu", None)
    assert row["text_prompt_CER"] == 0 and row["picture_prompt_CER"] > 0 and "utt_CER" in row
