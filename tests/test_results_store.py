import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import results_store  # noqa: E402

spec = importlib.util.spec_from_file_location("sync_results_to_hub", ROOT / "scripts" / "sync_results_to_hub.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_an_existing_file_is_used_as_it_is(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    calls = []
    assert results_store.local_csv(f, download=lambda *a: calls.append(a)) == f
    assert calls == []


def test_both_hub_layouts_are_tried_in_order():
    assert results_store.hub_candidates("results/zero_shot/m.csv") == [
        ("results/zero_shot/m.csv", config.ROOT), ("zero_shot/m.csv", config.ROOT / "results")]
    assert results_store.hub_candidates("other/m.csv") == [("other/m.csv", config.ROOT)]


def test_a_missing_file_falls_back_to_the_older_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    tried = []

    def download(name, local_dir):
        tried.append(name)
        if name.startswith("results/"):
            raise FileNotFoundError(name)
        out = Path(local_dir) / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("audio_id\n1\n")
        return out

    got = results_store.local_csv(tmp_path / "results" / "zero_shot" / "m.csv", download=download)
    assert tried == ["results/zero_shot/m.csv", "zero_shot/m.csv"]
    assert got == tmp_path / "results" / "zero_shot" / "m.csv" and got.exists()


def test_a_file_nowhere_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)

    def download(name, local_dir):
        raise FileNotFoundError(name)

    with pytest.raises(FileNotFoundError, match="sync_results_to_hub.py --upload"):
        results_store.local_csv(tmp_path / "results" / "zero_shot" / "gone.csv", download=download)


def test_files_outside_the_repo_are_refused(tmp_path):
    with pytest.raises(ValueError):
        results_store.repo_path(tmp_path / "elsewhere.csv")


def test_missing_on_hub_respects_both_layouts():
    local = ["results/zero_shot/a.csv", "results/zero_shot/b.csv", "results/zero_shot_en/c.csv"]
    hub = ["results/zero_shot/a.csv", "zero_shot_en/c.csv", "README.md"]
    assert sync.missing_on_hub(local, hub) == ["results/zero_shot/b.csv"]


def test_only_git_ignored_csvs_count_as_private(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("results/zero_shot/\n")
    (tmp_path / "results" / "zero_shot").mkdir(parents=True)
    (tmp_path / "results" / "zero_shot" / "m.csv").write_text("x\n")
    (tmp_path / "results" / "summary.csv").write_text("x\n")
    assert sync.private_csvs(tmp_path) == ["results/zero_shot/m.csv"]


def test_every_per_clip_reader_goes_through_local_csv():
    for f in ["phrase_match", "lm_decode_run", "error_analysis", "rover", "fluent_wer", "variant_wer", "compare_runs"]:
        assert "results_store.local_csv(" in (ROOT / "src" / f"{f}.py").read_text(), f
