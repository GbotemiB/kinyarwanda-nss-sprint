import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import paper_tables as pt


def _system(Ew, Lw, picture, U=None):
    Ew = np.array(Ew, dtype=float)
    return {"Ew": Ew, "Lw": np.array(Lw, dtype=float), "Ec": Ew, "Lc": np.array(Lw, dtype=float), "picture": np.array(picture),
            "U": np.array(U if U is not None else Ew / np.array(Lw), dtype=float)}


def test_loops_counts_fixed_clips_whatever_their_spelling():
    assert pt.loops(pd.DataFrame({"loop_fixed": [True, False, "True", "False", "1"]})) == 3
    assert pt.loops(pd.DataFrame({"prediction": ["a"]})) == 0


def test_rates_average_pooled_wer_over_seeds_and_split_picture_prompts():
    # two seeds, three clips of 10 words; seed 1 makes 3 + 0 + 3 errors, seed 2 makes 1 + 0 + 5
    sy = _system([[3, 0, 3], [1, 0, 5]], [10, 10, 10], [True, False, True])
    r = pt.rates(sy, np.arange(3))
    assert r["WER"] == 20.0  # (6/30 + 6/30) / 2
    assert r["picture_WER"] == 30.0  # picture clips 0 and 2: (6/20 + 6/20) / 2
    assert abs(r["utt_WER"] - 20.0) < 1e-9


def test_resamples_draw_whole_speakers_then_clips_and_are_seeded():
    speakers = np.array(["a", "a", "b", "b", "b"])
    one, two = pt.resamples(speakers, 5, seed=3), pt.resamples(speakers, 5, seed=3)
    assert all((x == y).all() for x, y in zip(one, two))
    assert all(set(speakers[idx]) <= {"a", "b"} and len(idx) in (4, 5, 6) for idx in one)


def test_latex_rows_carry_the_interval_and_a_group_header():
    table = pd.DataFrame([{"label": "A", "group": "baseline", "params": "1.55B", "WER": 39.9, "WER_low": 34.2, "WER_high": 46.2,
                           "picture_WER": 42.0, "CER": 13.7, "utt_WER": 38.4, "loops": 17}])
    lines = pt.latex_main(table).splitlines()
    assert lines[0] == "\\multicolumn{7}{l}{\\textit{baseline}} \\\\"
    assert lines[1] == "\\quad A & 1.55B & 39.9 {\\scriptsize [34.2, 46.2]} & 42.0 & 13.7 & 38.4 & 17 \\\\"
    pairs = pd.DataFrame([{"comparison": "X minus Y", "WER": -0.5, "WER_low": -3.0, "WER_high": 2.0, "picture_WER": 1.0, "picture_WER_low": 0.5,
                           "picture_WER_high": 1.5, "CER": 0.0, "CER_low": -1.0, "CER_high": 1.0, "utt_WER": -2.0, "utt_WER_low": -4.0,
                           "utt_WER_high": -0.1}])
    assert pt.latex_pairs(pairs).startswith("X minus Y & -0.5 {\\scriptsize [-3.0, +2.0]} & +1.0")


def test_pgf_data_puts_clean_speech_at_30_and_sorts_by_snr(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "OUT", tmp_path)
    noise = pd.DataFrame([
        {"language": "ky", "noise": "clean", "snr": None, "clean_trained_WER": 37.0, "noise_trained_WER": 37.2},
        {"language": "ky", "noise": "babble", "snr": 20, "clean_trained_WER": 39.8, "noise_trained_WER": 38.3},
        {"language": "ky", "noise": "babble", "snr": 0, "clean_trained_WER": 120.3, "noise_trained_WER": 80.3},
    ])
    pt.pgf_data(noise)
    assert (tmp_path / "noise_ky_babble.dat").read_text() == "snr base aug\n0 120.3 80.3\n20 39.8 38.3\n30 37.0 37.2\n"
