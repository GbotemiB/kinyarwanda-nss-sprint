import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import config


def test_root_contains_claude_md():
    assert (config.ROOT / "CLAUDE.md").exists()


def test_paths_are_under_root():
    assert config.DATA_DIR == config.ROOT / "data"
    assert config.RESULTS_DIR == config.ROOT / "results"
    assert config.RESULTS_DIR.is_dir()


def test_get_device_returns_valid_value():
    assert config.get_device() in {"cuda", "mps", "cpu"}


def test_hf_login_uses_token_from_environment(monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setenv("HF_TOKEN", "dummy-token")
    monkeypatch.setattr(huggingface_hub, "login", lambda **kw: calls.append(kw))
    config.hf_login()
    assert calls == [{"token": "dummy-token"}]


def test_hf_login_prompts_when_token_missing(monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "login", lambda **kw: calls.append(kw))
    config.hf_login()
    assert calls == [{}]
