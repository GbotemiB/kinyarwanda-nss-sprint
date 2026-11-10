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
    assert rx.result_patterns(_by_name()["nemo-ctc-ky-ft-10ep"]) == [
        "zero_shot/nemo-ctc-ky-ft-10ep.csv", "zero_shot/nemo-ctc-ky-ft-10ep-lm-*.csv", "zero_shot/validation/nemo-ctc-ky-ft-10ep.csv",
        "lm_decode_ky/*nemo-ctc-ky-ft-10ep*", "noise_ky/nemo-ctc-ky-ft-10ep.csv"]
    assert rx.result_patterns(_by_name()["parakeet-ctc-en-ft-10ep"])[0] == "zero_shot_en/parakeet-ctc-en-ft-10ep.csv"
    assert not any("summary" in p for p in rx.result_patterns(_by_name()["parakeet-ctc-en-ft-10ep"]))  # merged, never replaced


def test_own_rows_take_the_run_and_its_language_model_rows_but_not_seed_repeats():
    import pandas as pd

    s = pd.DataFrame({"model": ["p-10ep", "p-10ep-lm-mix", "p-10ep-s2", "p-10ep-s2-lm-cv", "other"]})
    assert list(rx.own_rows(s, "p-10ep")["model"]) == ["p-10ep", "p-10ep-lm-mix"]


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


def test_only_models_from_start_models_with_a_known_licence_are_public():
    exps = _by_name()
    assert rx.is_public(exps["parakeet-ctc-en-ft-10ep"]) and rx.is_public(exps["w2vbert-ky-ft-10ep"])
    assert rx.is_public(exps["whisper-small-en-ft-10ep"])  # openai/whisper-small, Apache-2.0
    assert rx.is_public(exps["whisper-small-ug-en-ft-10ep"])  # CDLI Ugandan card states no licence: public as "other", by decision
    assert not rx.is_public(exps["whisper-small-ke-en-ft-10ep"])
    assert all(e["base"] in rx.BASE_LICENCES or e["base"].startswith("cdli/") for e in exps.values()), "every start model needs a licence decision"


def test_model_card_carries_the_attribution_results_and_the_no_diagnosis_rule():
    e = _by_name()["nemo-ctc-ky-ft-10ep"]
    test = {"WER": 39.1, "CER": 12.9, "utt_WER": 40.5, "utt_CER": 14.0, "loops": 0, "WER_cdli": 38.0, "CER_cdli": 12.5, "utt_WER_cdli": 39.9}
    dev = {"WER": 45.0, "CER": 15.0, "utt_WER": 44.0, "utt_CER": 16.0, "loops": 0}
    card = rx.model_card(e, test, dev)
    assert card.startswith("---\nlanguage:\n- rw\nlicense: cc-by-4.0") and "base_model: nvidia/stt_rw_conformer_ctc_large" in card
    assert rx.ATTRIBUTION in card and "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0" in card
    assert "| test (9 speakers) | 39.1 | 12.9 | 40.5 | 14.0 | 0 |" in card and "| test, CDLI-style normaliser | 38.0 |" in card
    assert "diagnose" in card and "cannot be shared" in card


def test_model_card_works_without_results_and_for_english():
    card = rx.model_card(_by_name()["parakeet-ctc-en-ft-10ep"], None, None)
    assert "- en\nlicense: cc-by-4.0" in card and "| test (9 speakers) | n/a |" in card and "CDLI-style" not in card.split("## Results")[1].split("## Training")[0].split("|")[0]


def test_noise_augmented_runs_train_on_the_noisy_manifest_and_get_a_noise_evaluation(tmp_path):
    exps = _by_name()
    noisy, clean = exps["nemo-ctc-ky-ft-10ep-noise"], exps["nemo-ctc-ky-ft-10ep"]
    assert noisy["noise_aug"] and noisy["noise_eval"] and not clean["noise_aug"] and not clean["noise_eval"]
    for quick in (False, True):
        cmd = rx.train_command(noisy, tmp_path, "u", quick=quick)
        assert cmd[cmd.index("--manifests") + 1] == str(tmp_path / "nemo_ky_noisy")
    cmd = rx.train_command(clean, tmp_path, "u")
    assert cmd[cmd.index("--manifests") + 1] == str(tmp_path / "nemo_ky")
    ne = rx.noise_eval_command(noisy, tmp_path / "runs")
    assert ne[1:5] == ["src/noise_eval.py", "nemo-ctc-ft", "--language", "ky"]
    assert ne[ne.index("--weights") + 1] == str(tmp_path / "runs" / "nemo-ctc-ky-ft-10ep-noise" / "best.nemo")
    assert ne[ne.index("--label") + 1] == "nemo-ctc-ky-ft-10ep-noise" and ne[-2:] == ["--device", "cuda"]
    # the noise augmentation is NeMo only (the manifests are NeMo manifests)
    import yaml
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["experiments"] = [{**exps["w2vbert-ky-ft-10ep-s2"], "noise_aug": True}]
    for k in ("epochs", "patience", "kind_args"):
        cfg["experiments"][0].pop(k)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(AssertionError, match="noise_aug"):
        rx.load_experiments(bad)


def test_model_card_of_a_start_model_without_a_licence_says_so():
    card = rx.model_card(_by_name()["whisper-small-ug-en-ft-10ep-s3"], None, None)
    assert "license: other" in card and rx.UNCONFIRMED_LICENCE in card and rx.ATTRIBUTION in card
    assert rx.UNCONFIRMED_LICENCE not in rx.model_card(_by_name()["whisper-small-en-ft-10ep"], None, None)


class FakeApi:
    def __init__(self, private=None, files=()):
        self.private, self.files, self.calls = private, list(files), []

    def create_repo(self, repo_id, private, exist_ok):
        self.calls.append(("create", private))
        if self.private is None:
            self.private = private

    def model_info(self, repo_id):
        return type("Info", (), {"private": self.private})()

    def update_repo_settings(self, repo_id, private):
        self.calls.append(("switch", private))
        self.private = private

    def list_repo_files(self, repo_id):
        return self.files

    def delete_folder(self, path, repo_id, commit_message):
        self.calls.append(("delete", path))

    def super_squash_history(self, repo_id):
        self.calls.append(("squash",))


def test_prepare_repo_creates_or_switches_to_the_wanted_visibility():
    new = FakeApi()
    rx.prepare_repo(new, "u/a", private=False)
    assert new.private is False and ("switch", False) not in new.calls
    old_private = FakeApi(private=True)
    rx.prepare_repo(old_private, "u/a", private=False)
    assert old_private.private is False and ("switch", False) in old_private.calls


def test_free_private_checkpoint_deletes_the_resume_checkpoint_then_squashes():
    api = FakeApi(private=True, files=["best/model.safetensors", "last-checkpoint/optimizer.pt"])
    rx.free_private_checkpoint(api, "u/a")
    assert api.calls == [("delete", "last-checkpoint"), ("squash",)]
    no_ckpt = FakeApi(private=True, files=["best/model.safetensors"])
    rx.free_private_checkpoint(no_ckpt, "u/a")
    assert no_ckpt.calls == [("squash",)]


def test_learning_curve_runs_train_on_a_speaker_subset_manifest(tmp_path):
    exps = _by_name()
    for name, pct in (("nemo-ctc-ky-ft-10ep-frac25", 25), ("nemo-ctc-ky-ft-10ep-frac50", 50)):
        cmd = rx.train_command(exps[name], tmp_path, "u")
        assert cmd[cmd.index("--manifests") + 1] == str(tmp_path / f"nemo_ky_frac{pct}")
    assert exps["nemo-ctc-ky-ft-10ep"]["train_fraction"] == 1.0
    assert rx.manifest_dir(tmp_path, "ky") == tmp_path / "nemo_ky" and rx.manifest_dir(tmp_path, "ky", noisy=True) == tmp_path / "nemo_ky_noisy"
