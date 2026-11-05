import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_lm as bl


def test_prune_list_keeps_unigrams_and_bigrams_and_drops_singletons_above():
    assert bl.prune_list(2) == [0, 0]
    assert bl.prune_list(3) == [0, 0, 1]
    assert bl.prune_list(5) == [0, 0, 1, 1, 1]
    with pytest.raises(AssertionError, match="at least 2"):
        bl.prune_list(1)


def test_lmplz_command_has_the_order_one_prune_value_per_order_and_the_discount_fallback():
    cmd = bl.lmplz_command("/bin/lmplz", 4, "/tmp/x", memory="10%")
    assert cmd[:3] == ["/bin/lmplz", "-o", "4"]
    i = cmd.index("--prune")
    assert cmd[i + 1:i + 5] == ["0", "0", "1", "1"] and cmd[i + 5] == "-S"
    assert cmd[cmd.index("-S") + 1] == "10%" and cmd[cmd.index("-T") + 1] == "/tmp/x" and "--discount_fallback" in cmd


def test_build_binary_command_uses_the_trie_format():
    assert bl.build_binary_command("bb", "a.arpa", "a.bin") == ["bb", "trie", "a.arpa", "a.bin"]


def test_parse_query_summary_reads_the_four_numbers():
    text = "Perplexity including OOVs:\t321.5\nPerplexity excluding OOVs:\t250.25\nOOVs:\t12\nTokens:\t1000\n"
    assert bl.parse_query_summary(text) == {"ppl_with_oov": 321.5, "ppl_without_oov": 250.25, "oovs": 12.0, "tokens": 1000.0}
    with pytest.raises(AssertionError, match="not found"):
        bl.parse_query_summary("nothing here")


def test_library_env_prepends_the_folder_to_the_library_path(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/old")
    assert bl.library_env("/new")["LD_LIBRARY_PATH"] == "/new:/old"
    monkeypatch.delenv("LD_LIBRARY_PATH")
    assert bl.library_env("/new")["LD_LIBRARY_PATH"] == "/new"
    assert "LD_LIBRARY_PATH" not in bl.library_env(None)


def test_build_one_runs_the_three_programs_and_removes_the_arpa(tmp_path, monkeypatch):
    calls = []
    out = tmp_path / "out"

    def fake_run_to_file(command, source, target, env):
        calls.append(("lmplz", command[0]))
        Path(target).write_text("arpa text")

    class Done:
        stdout = "Perplexity including OOVs:\t100\nPerplexity excluding OOVs:\t90\nOOVs:\t3\nTokens:\t50\n"
        stderr = ""

    def fake_run(command, **kwargs):
        calls.append((Path(command[0]).name, command[1]))
        if Path(command[0]).name == "build_binary":
            Path(command[-1]).write_bytes(b"binary")
        return Done()

    monkeypatch.setattr(bl, "run_to_file", fake_run_to_file)
    monkeypatch.setattr(bl.subprocess, "run", fake_run)
    corpus, dev = tmp_path / "c.txt", tmp_path / "d.txt"
    corpus.write_text("a b\n")
    dev.write_text("a b\n")
    row = bl.build_one("/k", corpus, dev, out, "mix", 3, {})
    assert [c[0] for c in calls] == ["lmplz", "build_binary", "query"]
    assert row["name"] == "mix" and row["order"] == 3 and row["ppl_with_oov"] == 100.0 and row["binary_mb"] == 0
    assert (out / "mix_3gram.bin").exists() and not (out / "mix_3gram.arpa").exists()
