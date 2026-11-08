import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import paper_tables as pt


def test_loops_counts_fixed_clips_whatever_their_spelling():
    assert pt.loops(pd.DataFrame({"loop_fixed": [True, False, "True", "False", "1"]})) == 3
    assert pt.loops(pd.DataFrame({"prediction": ["a"]})) == 0


def test_latex_main_writes_one_group_header_per_group_and_dashes_for_missing_cpu():
    row = {"WER": 38.6, "WER_low": 34.0, "WER_high": 44.0, "CER": 12.6, "utt_WER": 39.3}
    table = pd.DataFrame([{"label": "A", "group": "baseline", "params": "1.55B", "cpu_s_2_threads": 17.64, **row},
                          {"label": "B", "group": "baseline", "params": "0.24B", "cpu_s_2_threads": None, **row},
                          {"label": "C", "group": "fine-tuned", "params": "0.12B", "cpu_s_2_threads": 0.81, **row}])
    lines = pt.latex_main(table).splitlines()
    assert lines[0] == "\\multicolumn{6}{l}{\\textit{baseline}} \\\\" and lines[3].startswith("\\multicolumn{6}{l}{\\textit{fine-tuned}}")
    assert lines[1] == "\\quad A & 1.55B & 38.6 {\\scriptsize [34.0, 44.0]} & 12.6 & 39.3 & 17.6 \\\\"
    assert lines[2].endswith("& -- \\\\") and lines[4].endswith("& 0.8 \\\\")


def test_pgf_data_puts_clean_speech_at_30_and_sorts_by_snr(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "OUT", tmp_path)
    noise = pd.DataFrame([
        {"language": "ky", "noise": "clean", "snr": None, "clean_trained_WER": 37.0, "noise_trained_WER": 37.2},
        {"language": "ky", "noise": "babble", "snr": 20, "clean_trained_WER": 39.8, "noise_trained_WER": 38.3},
        {"language": "ky", "noise": "babble", "snr": 0, "clean_trained_WER": 120.3, "noise_trained_WER": 80.3},
    ])
    pt.pgf_data(noise)
    assert (tmp_path / "noise_ky_babble.dat").read_text() == "snr base aug\n0 120.3 80.3\n20 39.8 38.3\n30 37.0 37.2\n"


def test_cpu_seconds_reads_the_two_thread_row_and_handles_unmeasured_models():
    assert pt.cpu_seconds(None) is None
    assert pt.cpu_seconds("no-such-model") is None
    assert abs(pt.cpu_seconds("whisper-ky-cdli") - 17.6) < 0.1
