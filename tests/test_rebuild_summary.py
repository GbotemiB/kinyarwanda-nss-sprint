import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import rebuild_summary as rs


def _row(model, split, clips, wer, device=None, peak=None):
    return {"model": model, "split": split, "clips": clips, "WER": wer, "device": device, "peak_memory_gb": peak}


def test_merge_replaces_matching_rows_keeps_others_and_carries_device_and_memory():
    old = pd.DataFrame([_row("a", "test", 10, 50.0, "cuda", 3.4), _row("b", "test", 10, 40.0, "cuda", 1.0)])
    new = pd.DataFrame([_row("a", "test", 10, 45.0), _row("c", "validation", 5, 30.0)])
    merged = rs.merge(old, new).set_index(["model", "split"])
    assert merged.loc[("a", "test"), "WER"] == 45.0 and merged.loc[("a", "test"), "device"] == "cuda"
    assert merged.loc[("a", "test"), "peak_memory_gb"] == 3.4  # carried over from the old row
    assert merged.loc[("b", "test"), "WER"] == 40.0 and ("c", "validation") in merged.index and len(merged) == 3


def test_merge_treats_old_rows_without_a_split_as_test():
    old = pd.DataFrame([{"model": "a", "clips": 10, "WER": 50.0}])
    merged = rs.merge(old, pd.DataFrame([_row("a", "test", 10, 45.0)]))
    assert len(merged) == 1 and merged["WER"].iloc[0] == 45.0


def test_merge_into_nothing_returns_the_new_rows():
    new = pd.DataFrame([_row("a", "test", 10, 45.0)])
    assert rs.merge(None, new).equals(new)
