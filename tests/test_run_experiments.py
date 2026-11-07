import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("run_experiments", ROOT / "scripts" / "molab" / "run_experiments.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

import models  # noqa: E402

CONFIG = ROOT / "experiments" / "finetune.yaml"


def _write(tmp_path, experiments):
    import yaml

    path = tmp_path / "x.yaml"
    path.write_text(yaml.safe_dump({"defaults": {"epochs": 10, "patience": 3, "nemo": ["--lr", "1e-4"], "whisper": [], "w2vbert": []},
                                    "experiments": experiments}))
    return path


def _by_name():
    return {e["name"]: e for e in rx.load_experiments(CONFIG)}


def test_the_real_list_loads_and_every_experiment_uses_the_shared_protocol():
    exps = rx.load_experiments(CONFIG)
    assert len(exps) >= 8
    assert all(e["epochs"] == 10 and e["patience"] == 3 for e in exps)
    assert all(e["score_as"] in models.MODELS for e in exps), "score_as must be a registry model"
    assert len({e["name"] for e in exps}) == len(exps)


def test_the_registry_loader_of_each_experiment_matches_its_kind():
    family = {"whisper": "hf_whisper", "nemo_ctc": "nemo_ctc", "nemo_rnnt": "nemo_rnnt", "w2vbert": "hf_w2vbert"}
    for e in rx.load_experiments(CONFIG):
        assert models.MODELS[e["score_as"]]["family"] == family[e["kind"]], e["name"]
        if e["kind"] == "whisper" and e["language"] == "en":
            assert models.MODELS[e["score_as"]]["language"] == "en", e["name"]


def test_every_seed_repeat_has_a_seed_42_partner_with_the_same_settings():
    exps = _by_name()
    for name, e in exps.items():
        if e["seed"] != 42:
            partner = exps[name.rsplit("-s", 1)[0]]
            assert {k: v for k, v in partner.items() if k not in ("name", "seed", "lm", "onnx")} == \
                   {k: v for k, v in e.items() if k not in ("name", "seed", "lm", "onnx")}, name


@pytest.mark.parametrize("bad, message", [
    ({"name": "a", "language": "en", "kind": "whisper", "base": "b", "score_as": "x", "lm": True}, "CTC NeMo"),
    ({"name": "a", "language": "fr", "kind": "whisper", "base": "b", "score_as": "x"}, "ky or en"),
    ({"name": "a", "language": "en", "kind": "lstm", "base": "b", "score_as": "x"}, "unknown kind"),
    ({"name": "a", "language": "ky", "kind": "w2vbert", "base": "other/model", "score_as": "x"}, "always starts"),
])
def test_bad_experiments_are_rejected_before_anything_runs(tmp_path, bad, message):
    with pytest.raises(AssertionError, match=message):
        rx.load_experiments(_write(tmp_path, [bad]))


def test_a_name_listed_twice_is_rejected(tmp_path):
    e = {"name": "a", "language": "en", "kind": "whisper", "base": "b", "score_as": "x"}
    with pytest.raises(AssertionError, match="twice"):
        rx.load_experiments(_write(tmp_path, [e, dict(e)]))


def test_nemo_training_command_uses_the_language_manifests_bf16_and_wandb():
    e = _by_name()["parakeet-ctc-en-ft-10ep"]
    cmd = rx.train_command(e, "/w", "user")
    assert cmd[1] == "src/finetune_nemo.py" and cmd[cmd.index("--manifests") + 1] == "/w/nemo_en"
    assert cmd[cmd.index("--precision") + 1] == "bf16-mixed" and "--wandb" in cmd and cmd[cmd.index("--model_type") + 1] == "ctc"
    assert cmd[cmd.index("--epochs") + 1] == "10" and cmd[cmd.index("--patience") + 1] == "3" and cmd[cmd.index("--seed") + 1] == "42"


def test_transducer_experiments_train_as_rnnt():
    cmd = rx.train_command(_by_name()["parakeet-tdt-en-ft-10ep"], "/w", "user")
    assert cmd[cmd.index("--model_type") + 1] == "rnnt"


def test_quick_checks_are_short_use_their_own_run_name_and_never_upload():
    for e in rx.load_experiments(CONFIG):
        cmd = rx.train_command(e, "/w", "user", quick=True)
        assert cmd[cmd.index("--run_name") + 1] == e["name"] + "-check"
        assert "--wandb" not in cmd and "--hub_model_id" not in cmd and "--max_steps" in cmd
        assert int(cmd[len(cmd) - cmd[::-1].index("--max_steps")]) <= 10  # the last --max_steps wins


def test_whisper_and_w2vbert_push_checkpoints_to_their_own_repo_and_can_fetch_them():
    exps = _by_name()
    for name in ("whisper-small-ug-en-ft-10ep", "w2vbert-ky-ft-10ep"):
        cmd = rx.train_command(exps[name], "/w", "user")
        assert cmd[cmd.index("--hub_model_id") + 1] == f"user/{name}"
        fetch = rx.fetch_command(exps[name], "user")
        assert "--fetch_only" in fetch and fetch[fetch.index("--hub_model_id") + 1] == f"user/{name}"
    assert rx.fetch_command(exps["parakeet-ctc-en-ft-10ep"], "user") is None  # NeMo restarts


def test_w2vbert_command_gets_no_base_argument():
    assert "--base" not in rx.train_command(_by_name()["w2vbert-ky-ft-10ep"], "/w", "user")


def test_scoring_runs_dev_then_test_with_the_saved_weights_under_the_experiment_name():
    e = _by_name()["nemo-ctc-ky-ft-10ep"]
    dev, test = rx.score_commands(e, "/runs")
    for cmd, split in ((dev, "validation"), (test, "test")):
        assert cmd[2] == "nemo-ctc-ft" and cmd[cmd.index("--weights") + 1] == "/runs/nemo-ctc-ky-ft-10ep/best.nemo"
        assert cmd[cmd.index("--label") + 1] == e["name"] and cmd[cmd.index("--split") + 1] == split and "--all" in cmd
    assert rx.weights_path(_by_name()["whisper-small-en-ft-10ep"], "/runs") == Path("/runs/whisper-small-en-ft-10ep/best")


def test_result_patterns_follow_the_language_folders():
    assert rx.result_patterns(_by_name()["nemo-ctc-ky-ft-10ep"])[:4] == [
        "zero_shot/nemo-ctc-ky-ft-10ep.csv", "zero_shot/nemo-ctc-ky-ft-10ep-lm-*.csv", "zero_shot/validation/nemo-ctc-ky-ft-10ep.csv",
        "zero_shot_summary.csv"]
    assert rx.result_patterns(_by_name()["parakeet-ctc-en-ft-10ep"])[3] == "zero_shot_en_summary.csv"


def test_is_done_needs_the_done_file_and_treats_a_missing_repo_as_not_done():
    from huggingface_hub.errors import RepositoryNotFoundError

    class Api:
        def __init__(self, files):
            self.files = files

        def list_repo_files(self, repo_id):
            if self.files is None:
                error = RepositoryNotFoundError.__new__(RepositoryNotFoundError)  # the real class needs an HTTP response
                Exception.__init__(error, "missing")
                raise error
            return self.files

    assert rx.is_done(Api(["best/model.safetensors", "experiment.json"]), "u/x")
    assert not rx.is_done(Api(["last-checkpoint/model.safetensors"]), "u/x")  # an interrupted run is not done
    assert not rx.is_done(Api(None), "u/x")


def test_dry_run_of_the_whole_list_runs_nothing_and_reports_every_experiment(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x"])
    rx.main(type("A", (), {"config": str(CONFIG), "work": str(tmp_path), "hub_user": "user", "only": None, "dry_run": True})())
    out = capsys.readouterr().out
    assert out.count("DRY RUN:") >= 8 * 4 and "ALL FINISHED" in out and "failed" not in out.split("ALL FINISHED")[1]
    assert not any(tmp_path.iterdir())  # nothing written


def test_only_rejects_unknown_names(tmp_path):
    with pytest.raises(AssertionError, match="not in"):
        rx.main(type("A", (), {"config": str(CONFIG), "work": str(tmp_path), "hub_user": "u", "only": ["nope"], "dry_run": True})())
