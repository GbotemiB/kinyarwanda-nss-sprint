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


# --- data selection
def test_choose_rows_all_when_n_is_none():
    assert data.choose_rows(["a", "b", "a"], None) == [0, 1, 2]


def test_choose_rows_spreads_over_speakers():
    speakers = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
    chosen = data.choose_rows(speakers, 6)
    assert len(chosen) == 6
    assert {speakers[i] for i in chosen} == {"a", "b", "c"}


def test_choose_rows_is_deterministic():
    speakers = ["a", "b", "c"] * 5
    assert data.choose_rows(speakers, 7) == data.choose_rows(speakers, 7)


# --- resume and summary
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
