import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import finetune_nemo as fn


def test_defaults_match_the_plan():
    a = fn.parse_args([])
    assert a.run_name == "nemo-ctc-ft" and a.pretrained == "nvidia/stt_rw_conformer_ctc_large"
    assert a.batch * a.accum == 16 and a.lr == 5e-5 and a.epochs == 10 and a.wandb is False


def test_check_manifests_names_the_missing_files_and_the_command(tmp_path):
    (tmp_path / "train.json").write_text("{}\n")
    with pytest.raises(AssertionError, match="validation.json") as err:
        fn.check_manifests(tmp_path)
    assert "make_nemo_manifests.py" in str(err.value)


def test_check_manifests_returns_both_paths(tmp_path):
    for name in ("train", "validation"):
        (tmp_path / f"{name}.json").write_text("{}\n")
    assert set(fn.check_manifests(tmp_path)) == {"train", "validation"}


def test_manifest_hours_adds_the_durations(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("\n".join(json.dumps({"audio_filepath": "a", "duration": d, "text": "x"}) for d in (1800, 1800)) + "\n")
    assert fn.manifest_hours(path) == (1.0, 2)


def test_train_and_validation_configs_differ_only_in_shuffling(tmp_path):
    a = fn.parse_args(["--batch", "4", "--workers", "2", "--max_duration", "25"])
    train, val = fn.train_ds_config(a, tmp_path / "t.json"), fn.val_ds_config(a, tmp_path / "v.json")
    assert train["shuffle"] is True and val["shuffle"] is False
    assert train["batch_size"] == 4 and train["max_duration"] == 25 and train["sample_rate"] == 16000
    assert train["manifest_filepath"].endswith("t.json") and val["manifest_filepath"].endswith("v.json")
    assert {k for k in train if train[k] != val[k]} == {"shuffle", "manifest_filepath"}


def test_optim_config_uses_adamw_with_cosine_schedule_and_warmup():
    cfg = fn.optim_config(fn.parse_args(["--lr", "1e-4", "--warmup_ratio", "0.2"]))
    assert cfg["name"] == "adamw" and cfg["lr"] == 1e-4
    assert cfg["sched"]["name"] == "CosineAnnealing" and cfg["sched"]["warmup_ratio"] == 0.2


def test_trainer_kwargs_use_mixed_precision_only_on_a_gpu():
    a = fn.parse_args(["--epochs", "3", "--accum", "2"])
    gpu, cpu = fn.trainer_kwargs(a, cuda=True), fn.trainer_kwargs(a, cuda=False)
    assert gpu["accelerator"] == "gpu" and gpu["precision"] == "16-mixed"
    assert cpu["accelerator"] == "cpu" and cpu["precision"] == 32
    assert gpu["max_epochs"] == 3 and gpu["accumulate_grad_batches"] == 2 and "val_check_interval" not in gpu


def test_validation_interval_is_only_set_when_asked_for():
    assert fn.trainer_kwargs(fn.parse_args(["--val_check_steps", "200"]), True)["val_check_interval"] == 200


class _ConfigLikeObject:  # stands in for the NeMo DictConfig that a Lightning checkpoint holds
    pass


def test_best_weights_load_from_a_checkpoint_that_holds_a_config_object(tmp_path):
    import torch

    net = torch.nn.Linear(3, 2)
    path = tmp_path / "best.ckpt"
    torch.save({"state_dict": net.state_dict(), "hyper_parameters": {"cfg": _ConfigLikeObject()}}, path)
    with pytest.raises(Exception):  # the default weights-only mode refuses it, which is what failed on Colab
        torch.load(path, map_location="cpu", weights_only=True)
    other = torch.nn.Linear(3, 2)
    fn.load_best_weights(other, path)
    assert torch.equal(other.weight, net.weight) and torch.equal(other.bias, net.bias)


def test_baseline_wer_is_read_from_the_validate_result_and_is_none_when_missing():
    assert fn.baseline_wer_from([{"val_loss": 1.2, "val_wer": 0.63}]) == 0.63
    assert fn.baseline_wer_from([{"val_loss": 1.2}]) is None
    assert fn.baseline_wer_from([]) is None and fn.baseline_wer_from(None) is None


def test_baseline_measurement_can_be_skipped():
    assert fn.parse_args([]).skip_baseline is False and fn.parse_args(["--skip_baseline"]).skip_baseline is True


def test_freeze_bn_callback_keeps_batch_norm_layers_in_eval_mode_and_leaves_other_layers_alone():
    import types

    import torch

    pl = types.SimpleNamespace(Callback=object)  # the real Callback base class comes from lightning
    callback = fn.freeze_bn_callback(pl)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.5))
    model.train()
    before = model[1].running_mean.clone()
    callback.on_train_batch_start(None, model, None, 0)
    assert model[1].training is False and model[0].training is True and model[2].training is True
    model(torch.randn(8, 4) + 5.0)  # a batch in this mode must not move the stored statistics
    assert torch.equal(model[1].running_mean, before)


def test_freeze_bn_is_on_by_default_and_can_be_turned_off():
    assert fn.parse_args([]).freeze_bn is True and fn.parse_args(["--freeze_bn"]).freeze_bn is True
    assert fn.parse_args(["--no-freeze_bn"]).freeze_bn is False


def test_find_best_checkpoint_picks_the_lowest_val_wer_in_the_file_name(tmp_path):
    assert fn.find_best_checkpoint(tmp_path) is None
    for name in ("best-epoch=0-val_wer=0.5120.ckpt", "best-epoch=2-val_wer=0.4310.ckpt", "last.ckpt", "other.ckpt"):
        (tmp_path / name).write_bytes(b"x")
    assert fn.find_best_checkpoint(tmp_path).name == "best-epoch=2-val_wer=0.4310.ckpt"


def test_progress_callback_prints_validations_and_skips_the_sanity_check(capsys):
    import types

    cb = fn.progress_callback(types.SimpleNamespace(Callback=object), every=100)
    trainer = types.SimpleNamespace(callback_metrics={"val_wer": 0.5, "val_loss": 12.0, "train_loss": 1.25},
                                    current_epoch=1, global_step=240, sanity_checking=False, is_global_zero=True)
    cb.on_validation_end(trainer, None)
    cb.on_train_batch_end(trainer, None, None, None, 200)
    cb.on_train_batch_end(trainer, None, None, None, 7)  # not a multiple of 100, prints nothing
    trainer.sanity_checking = True
    cb.on_validation_end(trainer, None)
    out = capsys.readouterr().out.splitlines()
    assert out == ["[validation] epoch 1 step 240: val_wer 0.5000 val_loss 12.00",
                   "[train] epoch 1 batch 200 step 240: loss 1.250"]


def test_progress_bar_can_be_turned_off_and_export_mode_exists():
    assert fn.parse_args([]).progress_bar is True and fn.parse_args(["--no-progress_bar"]).progress_bar is False
    assert fn.trainer_kwargs(fn.parse_args(["--no-progress_bar"]), True)["enable_progress_bar"] is False
    assert fn.parse_args(["--export_best"]).export_best is True


def test_one_gpu_is_the_default_and_leaves_the_trainer_without_a_strategy():
    a = fn.parse_args([])
    assert a.gpus == 1 and fn.effective_batch(a) == 16
    kwargs = fn.trainer_kwargs(a, cuda=True)
    assert kwargs["devices"] == 1 and "strategy" not in kwargs


def test_two_gpus_use_ddp_and_halving_accum_keeps_the_effective_batch():
    a = fn.parse_args(["--gpus", "2", "--batch", "8", "--accum", "1"])
    assert fn.effective_batch(a) == 16
    kwargs = fn.trainer_kwargs(a, cuda=True)
    assert kwargs["devices"] == 2 and kwargs["strategy"] == "ddp" and kwargs["accumulate_grad_batches"] == 1
    assert fn.effective_batch(fn.parse_args(["--gpus", "2"])) == 32  # forgetting to halve accum doubles the batch


def test_gpus_are_ignored_without_cuda():
    kwargs = fn.trainer_kwargs(fn.parse_args(["--gpus", "2"]), cuda=False)
    assert kwargs["accelerator"] == "cpu" and kwargs["devices"] == 1 and "strategy" not in kwargs


def test_check_gpus_rejects_more_gpus_than_visible_and_less_than_one():
    fn.check_gpus(fn.parse_args(["--gpus", "2"]), available=2)
    with pytest.raises(AssertionError, match="only 1 GPU"):
        fn.check_gpus(fn.parse_args(["--gpus", "2"]), available=1)
    with pytest.raises(AssertionError, match="at least 1"):
        fn.check_gpus(fn.parse_args(["--gpus", "0"]), available=2)


def test_is_main_process_follows_local_rank(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert fn.is_main_process() is True
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert fn.is_main_process() is True
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert fn.is_main_process() is False


def test_progress_callback_prints_nothing_on_the_other_ddp_processes(capsys):
    import types

    cb = fn.progress_callback(types.SimpleNamespace(Callback=object), every=100)
    trainer = types.SimpleNamespace(callback_metrics={"val_wer": 0.5, "val_loss": 12.0, "train_loss": 1.25},
                                    current_epoch=1, global_step=240, sanity_checking=False, is_global_zero=False)
    cb.on_validation_end(trainer, None)
    cb.on_train_batch_end(trainer, None, None, None, 200)
    assert capsys.readouterr().out == ""


def test_model_type_defaults_to_ctc_and_sets_the_run_name_and_pretrained_model():
    ctc, rnnt = fn.parse_args([]), fn.parse_args(["--model_type", "rnnt"])
    assert ctc.model_type == "ctc" and ctc.run_name == "nemo-ctc-ft" and ctc.pretrained == "nvidia/stt_rw_conformer_ctc_large"
    assert rnnt.run_name == "nemo-rnnt-ft" and rnnt.pretrained == "nvidia/stt_rw_conformer_transducer_large"
    custom = fn.parse_args(["--model_type", "rnnt", "--run_name", "x", "--pretrained", "/a/b.nemo"])
    assert custom.run_name == "x" and custom.pretrained == "/a/b.nemo"


def _fake_nemo(monkeypatch):
    """A stand-in for nemo.collections.asr that records which class was asked to load the model."""
    import sys
    import types

    calls = []

    def model_class(kind):
        class Model:
            @classmethod
            def from_pretrained(cls, name, map_location=None):
                calls.append((kind, "from_pretrained", name))
                return cls

            @classmethod
            def restore_from(cls, path, map_location=None):
                calls.append((kind, "restore_from", path))
                return cls

        return Model

    asr = types.ModuleType("nemo.collections.asr")
    asr.models = types.SimpleNamespace(EncDecCTCModelBPE=model_class("ctc"), EncDecRNNTBPEModel=model_class("rnnt"))
    collections, nemo = types.ModuleType("nemo.collections"), types.ModuleType("nemo")
    collections.asr, nemo.collections = asr, collections
    for name, module in (("nemo", nemo), ("nemo.collections", collections), ("nemo.collections.asr", asr)):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_load_pretrained_uses_the_class_of_the_model_type(monkeypatch):
    calls = _fake_nemo(monkeypatch)
    fn.load_pretrained("nvidia/x")
    fn.load_pretrained("nvidia/y", "rnnt")
    fn.load_pretrained("/runs/best.nemo", "rnnt")
    assert calls == [("ctc", "from_pretrained", "nvidia/x"), ("rnnt", "from_pretrained", "nvidia/y"), ("rnnt", "restore_from", "/runs/best.nemo")]


def test_precision_can_be_bf16_on_a_gpu_but_the_cpu_stays_fp32():
    a = fn.parse_args(["--precision", "bf16-mixed"])
    assert fn.trainer_kwargs(a, cuda=True)["precision"] == "bf16-mixed"
    assert fn.trainer_kwargs(a, cuda=False)["precision"] == 32


def test_precision_rejects_unknown_values():
    with pytest.raises(SystemExit):
        fn.parse_args(["--precision", "fp8"])
