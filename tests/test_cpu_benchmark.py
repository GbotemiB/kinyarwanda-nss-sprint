import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cpu_benchmark as cb


def test_summarise_median_mean_and_real_time_factor():
    s = cb.summarise([1.0, 2.0, 3.0], [10.0, 10.0, 10.0])
    assert s["median_s_per_clip"] == 2.0
    assert s["mean_s_per_clip"] == 2.0
    assert s["real_time_factor"] == 0.2  # 6 s of decoding for 30 s of audio


def test_summarise_slower_than_real_time_is_above_one():
    assert cb.summarise([20.0], [10.0])["real_time_factor"] == 2.0


def test_append_row_writes_header_once(tmp_path):
    path = tmp_path / "b.csv"
    row = {c: 1 for c in cb.COLUMNS}
    cb.append_row(path, row)
    cb.append_row(path, row)
    df = pd.read_csv(path)
    assert list(df.columns) == cb.COLUMNS
    assert len(df) == 2


def test_cpu_name_returns_text():
    assert isinstance(cb.cpu_name(), str) and cb.cpu_name()


def test_model_size_mb_uses_size_mb_when_present_and_is_empty_otherwise():
    class WithSize:
        def size_mb(self):
            return 123.4

    assert cb.model_size_mb(WithSize()) == 123
    assert cb.model_size_mb(object()) == ""
