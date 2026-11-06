import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import error_analysis as ea
import scoring


def test_error_types_split_substitutions_by_closeness():
    out = ea.error_types(["pariki nziza cyane muri"], ["parike nziza imodoka"])
    # 4 reference words: pariki->parike near, cyane->imodoka far, muri deleted
    assert out == {"sub_near": 25.0, "sub_mid": 0.0, "sub_far": 25.0, "deletion": 25.0, "insertion": 0.0, "total": 75.0}


def test_error_types_count_insertions_and_mid_substitutions():
    out = ea.error_types(["umuhanda"], ["wa umuhana"])
    assert out["sub_near"] == 100.0 and out["insertion"] == 100.0 and out["total"] == 200.0
    assert ea.error_types(["abana"], ["abato"])["sub_mid"] == 100.0


def test_absolute_interval_is_exact_for_identical_speakers_and_wider_when_they_differ():
    same = ea.absolute_interval(np.repeat(["a", "b", "c"], 10), np.full(30, 2), np.full(30, 10), n_boot=300)
    assert same == {"value": 20.0, "low": 20.0, "high": 20.0}
    errors = np.concatenate([np.full(10, 1), np.full(10, 5), np.full(10, 9)])
    wide = ea.absolute_interval(np.repeat(["a", "b", "c"], 10), errors, np.full(30, 10), n_boot=300)
    assert wide["value"] == 50.0 and wide["low"] < 40 and wide["high"] > 60


def _frame():
    df = pd.DataFrame({"audio_id": ["c1", "c2", "c3", "c4"], "speaker_id": ["s1", "s1", "s2", "s2"],
                       "prompt_type": ["text prompt", "picture prompt"] * 2, "audio_length": 3.0,
                       "reference": ["mu muhanda", "ni byiza", "mu muhanda", "ni byiza"],
                       "prediction": ["mu muhanda", "ni", "mu muhana", "ni byiza"], "loop_fixed": False, "seconds": 0.1})
    df["prediction_raw"] = df["prediction"]
    return scoring.prepare(df).merge(pd.DataFrame({"speaker_id": ["s1", "s2"], "severity": ["Mild", "Severe"]}), on="speaker_id")


def test_headline_reports_the_three_metrics_with_intervals():
    row = ea.headline(_frame(), n_boot=200)
    assert row["WER"] == 25.0 and row["WER_low"] <= 25.0 <= row["WER_high"]
    assert set(row) == {f"{k}{s}" for k in ("WER", "CER", "utt_WER") for s in ("", "_low", "_high")}


def test_by_group_gives_one_row_per_group():
    out = ea.by_group(_frame(), "severity")
    assert list(out.index) == ["Mild", "Severe"]
    assert out.loc["Mild", "deletion"] == 25.0 and out.loc["Severe", "sub_near"] == 25.0
