import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import denoise_compare as dc


def _run(preds):
    refs = ["mu mwaka ushize", "ndashaka amazi", "murakoze cyane", "ni byiza"]
    return pd.DataFrame({"audio_id": ["a", "b", "c", "d"], "speaker_id": ["s1", "s1", "s2", "s2"], "reference": refs,
                         "prediction": preds, "prediction_raw": preds, "noise": "white", "snr": 0})


def test_compare_gives_pooled_wer_before_after_and_pairs_clips_by_id():
    base = _run(["mu mwaka ushize", "ndashaka amazi", "murakoze cyane", "ni byiza"])  # perfect
    new = _run(["mu mwaka", "ndashaka amazi", "murakoze cyane", "ni byiza"])          # one deletion in 9 words
    t = dc.compare(base, new.iloc[::-1], "ky")  # reversed row order must not matter
    row = t.iloc[0]
    assert row["condition"] == "white 0" and row["clips"] == 4
    assert row["WER"] == 0.0 and row["WER_denoised"] == round(100 / 9, 1) and row["WER_change"] == round(100 / 9, 1)
    assert row["WER_change_low"] >= 0 and row["WER_change_high"] > 0


def test_cdli_normaliser_joins_the_elision_apostrophe_for_kinyarwanda():
    base = pd.DataFrame({"audio_id": ["a"], "speaker_id": ["s"], "reference": ["n'abantu"], "prediction": ["nabantu"],
                         "prediction_raw": ["nabantu"], "noise": "clean", "snr": ""})
    assert dc.clip_errors(base, "ky")["we"].tolist() == [0]
    assert dc.clip_errors(base, "en")["we"].tolist()[0] > 0  # the plain normaliser splits n'abantu into two words


def test_bootstrap_interval_is_zero_when_nothing_changes_and_is_seeded():
    err, ref = np.array([1, 2, 0, 3]), np.array([5, 5, 5, 5])
    assert dc.speaker_bootstrap(["a", "a", "b", "b"], err, err, ref) == (0.0, 0.0)
    new = np.array([2, 2, 1, 3])
    assert dc.speaker_bootstrap(["a", "a", "b", "b"], err, new, ref, seed=1) == dc.speaker_bootstrap(["a", "a", "b", "b"], err, new, ref, seed=1)
