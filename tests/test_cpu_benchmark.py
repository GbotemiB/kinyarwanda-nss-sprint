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


def test_run_one_loads_the_given_weights_and_writes_the_label(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "a.wav", np.zeros(16000, dtype="float32"), 16000)
    pd.DataFrame({"file": ["a.wav"]}).to_csv(tmp_path / "sample.csv", index=False)
    seen = {}

    class FakeModel:
        def transcribe(self, arrays):
            return [""]

    def fake_load(name, num_threads, device, repo):
        seen.update(name=name, repo=repo, threads=num_threads, device=device)
        return FakeModel()

    monkeypatch.setattr(cb, "sample_dir", lambda language: tmp_path)
    monkeypatch.setattr(cb.models, "load_model", fake_load)
    monkeypatch.setattr(cb, "run_clips", lambda model, arrays: [("", 0.5) for _ in arrays])
    monkeypatch.setattr(cb, "OUT_CSV", tmp_path / "out.csv")
    cb.run_one("nemo-ctc-ft", 2, 1, weights="/x/best.nemo", label="nemo-ctc-lr1e-4")
    assert seen == {"name": "nemo-ctc-ft", "repo": "/x/best.nemo", "threads": 2, "device": "cpu"}
    row = pd.read_csv(tmp_path / "out.csv").iloc[0]
    assert row["model"] == "nemo-ctc-lr1e-4" and row["threads"] == 2 and row["median_s_per_clip"] == 0.5


def test_weights_and_label_must_be_given_together():
    import subprocess

    src = Path(__file__).resolve().parent.parent / "src" / "cpu_benchmark.py"
    done = subprocess.run([sys.executable, str(src), "w2vbert-ky", "--weights", "x"], capture_output=True, text=True)
    assert done.returncode == 2 and "--weights and --label go together" in done.stderr


def test_run_one_reads_the_sample_clips_of_the_language(monkeypatch, tmp_path):
    import numpy as np
    import soundfile as sf

    asked = []
    folder = tmp_path / "en"
    folder.mkdir()
    sf.write(folder / "a.wav", np.zeros(16000, dtype="float32"), 16000)
    pd.DataFrame({"file": ["a.wav"]}).to_csv(folder / "sample.csv", index=False)

    class FakeModel:
        def transcribe(self, arrays):
            return ["x"] * len(arrays)

    monkeypatch.setattr(cb, "sample_dir", lambda language: asked.append(language) or folder)
    monkeypatch.setattr(cb.models, "load_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(cb, "OUT_CSV", tmp_path / "out.csv")
    cb.run_one("whisper-tiny-en", 1, 1, language="en")
    assert asked == ["en"] and pd.read_csv(tmp_path / "out.csv")["clips"].iloc[0] == 1


def test_summarise_reports_the_slowest_clip():
    assert cb.summarise([1.0, 9.0, 2.0], [10.0, 10.0, 10.0])["max_s_per_clip"] == 9.0


def test_append_row_keeps_old_rows_when_a_column_was_added(tmp_path):
    path = tmp_path / "b.csv"
    old_columns = [c for c in cb.COLUMNS if c != "max_s_per_clip"]
    import pandas as pd
    pd.DataFrame([{c: 1 for c in old_columns} | {"model": "old"}], columns=old_columns).to_csv(path, index=False)
    cb.append_row(path, {c: 2 for c in cb.COLUMNS} | {"model": "new"})
    df = pd.read_csv(path)
    assert list(df.columns) == cb.COLUMNS and list(df["model"]) == ["old", "new"]
    assert df.loc[0, "median_s_per_clip"] == 1 and pd.isna(df.loc[0, "max_s_per_clip"]) and df.loc[1, "max_s_per_clip"] == 2


def test_run_one_writes_to_the_given_file_and_records_how_busy_the_cpu_was(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "a.wav", np.zeros(16000, dtype="float32"), 16000)
    pd.DataFrame({"file": ["a.wav"]}).to_csv(tmp_path / "sample.csv", index=False)

    class FakeModel:
        def transcribe(self, arrays):
            return [""] * len(arrays)

    monkeypatch.setattr(cb, "sample_dir", lambda language: tmp_path)
    monkeypatch.setattr(cb.models, "load_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(cb, "cpu_busy_pct", lambda: 12.3)
    monkeypatch.setattr(cb, "OUT_CSV", tmp_path / "default.csv")
    cb.run_one("whisper-tiny-en", 1, 1, out=tmp_path / "unified.csv")
    row = pd.read_csv(tmp_path / "unified.csv").iloc[0]
    assert row["cpu_busy_pct"] == 12.3 and not (tmp_path / "default.csv").exists()
