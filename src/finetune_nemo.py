# Fine-tune the NeMo Conformer-CTC Kinyarwanda model (about 120M parameters) on the CDLI train split.
# Needs the nemo_toolkit package, so run it on Linux (molab: scripts/molab/run_experiments.py; Kaggle: notebooks/kaggle_nemo_unattended.ipynb), not on the Mac.
# Data: NeMo manifests from src/make_nemo_manifests.py (train.json and validation.json). The checkpoint is chosen on
# validation WER. The test split is not touched here: score it afterwards with
#   python src/zero_shot.py nemo-ctc-ft --split test --all      (and --split validation)
# which writes the same per-clip CSV and CDLI-style summary as every other model.
# Writes runs/<run name>/best.nemo and summary.json. Never trains on `extra`.
# Usage: python src/finetune_nemo.py --run_name nemo-ctc-ft --manifests /content/nemo_data [--epochs 10] [--wandb]
#        The RNN-T (transducer) model: add --model_type rnnt (the run name then defaults to nemo-rnnt-ft, and the weights come from
#        nvidia/stt_rw_conformer_transducer_large). Score it with: python src/zero_shot.py nemo-rnnt-ft ...
#        Quick check: --max_steps 20 --epochs 1 --batch 4 --accum 1 --workers 2
#        Two GPUs (Kaggle T4 x2): add --gpus 2 and halve --accum (the effective batch is batch x accum x gpus). Lightning starts
#        the second process by running this script again, so everything that prints or writes is done on the main process only.
import argparse
import json
import os
import re
import time
from pathlib import Path

import config
from finetune_w2vbert import git_commit, setup_wandb

PRETRAINED = "nvidia/stt_rw_conformer_ctc_large"
PRETRAINED_RNNT = "nvidia/stt_rw_conformer_transducer_large"
MODEL_CLASSES = {"ctc": "EncDecCTCModelBPE", "rnnt": "EncDecRNNTBPEModel"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_type", choices=sorted(MODEL_CLASSES), default="ctc", help="ctc (Conformer-CTC) or rnnt (Conformer-Transducer)")
    ap.add_argument("--run_name", default=None, help="the registry entries nemo-ctc-ft and nemo-rnnt-ft expect these names (default: nemo-<model_type>-ft)")
    ap.add_argument("--manifests", default=str(config.ROOT / "data" / "nemo"), help="folder with train.json and validation.json")
    ap.add_argument("--pretrained", default=None, help="Hugging Face name or a local .nemo file (default: the Kinyarwanda model of the model type)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides epochs (use for quick checks)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8, help="clips per step on the GPU")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = batch x accum x gpus)")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs (more than 1 uses DDP, one process per GPU)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_duration", type=float, default=30.0, help="longer clips are skipped")
    ap.add_argument("--patience", type=int, default=3, help="stop after this many validations with no gain")
    ap.add_argument("--val_check_steps", type=int, default=None, help="validate every this many batches (default: every epoch)")
    ap.add_argument("--freeze_bn", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the batch-norm statistics of the pretrained model fixed (default on: with small batches they got "
                         "overwritten and validation WER doubled in 16 steps). Use --no-freeze_bn to turn it off")
    ap.add_argument("--progress_bar", action=argparse.BooleanOptionalAction, default=True,
                    help="the per-batch progress bar. Turn it off (--no-progress_bar) for logs that are saved to a file")
    ap.add_argument("--export_best", action="store_true",
                    help="no training: make best.nemo from the best checkpoint in runs/<run name>/ckpt (for a run that was stopped)")
    ap.add_argument("--skip_baseline", action="store_true", help="do not measure the validation WER of the pretrained model first")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="random seed (repeat a run with other seeds to measure run-to-run noise)")
    ap.add_argument("--precision", choices=["16-mixed", "bf16-mixed", "32"], default="16-mixed",
                    help="GPU precision. bf16-mixed for large models that overflow in fp16 (Parakeet-CTC 0.6B gave nan loss); needs a bf16 GPU")
    ap.add_argument("--wandb", action="store_true", help="log numbers only to Weights and Biases (needs WANDB_API_KEY)")
    ap.add_argument("--wandb_project", default="kinyarwanda-nss-sprint")
    ap.add_argument("--wandb_entity", default=None)
    a = ap.parse_args(argv)
    a.run_name = a.run_name or f"nemo-{a.model_type}-ft"
    a.pretrained = a.pretrained or (PRETRAINED_RNNT if a.model_type == "rnnt" else PRETRAINED)
    return a


def check_manifests(folder):
    """The train and validation manifests, or a clear error that says how to make them."""
    folder = Path(folder)
    paths = {name: folder / f"{name}.json" for name in ("train", "validation")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    assert not missing, f"missing {missing}. Make them with: python src/make_nemo_manifests.py --out {folder}"
    return paths


def manifest_hours(path):
    """Hours of audio and number of clips in a manifest."""
    durations = [json.loads(line)["duration"] for line in Path(path).read_text().splitlines() if line.strip()]
    return sum(durations) / 3600, len(durations)


def train_ds_config(a, manifest):
    return {"manifest_filepath": str(manifest), "sample_rate": 16000, "batch_size": a.batch, "shuffle": True,
            "num_workers": a.workers, "pin_memory": True, "max_duration": a.max_duration, "min_duration": 0.1,
            "trim_silence": False, "use_start_end_token": False}


def val_ds_config(a, manifest):
    return {**train_ds_config(a, manifest), "shuffle": False}


def optim_config(a):
    return {"name": "adamw", "lr": a.lr, "betas": [0.9, 0.98], "weight_decay": a.weight_decay,
            "sched": {"name": "CosineAnnealing", "warmup_ratio": a.warmup_ratio, "min_lr": 1e-6}}


def effective_batch(a):
    """Clips per optimiser step: every GPU sees `batch` clips per batch and gradients are summed over `accum` batches."""
    return a.batch * a.accum * a.gpus


def check_gpus(a, available):
    """Fail before any model is loaded if more GPUs are asked for than the machine has."""
    assert a.gpus >= 1, "--gpus must be at least 1"
    assert a.gpus <= available, f"--gpus {a.gpus} asked for, but only {available} GPU(s) are visible"


def is_main_process():
    """False in the extra processes that Lightning starts for DDP (it sets LOCAL_RANK for them), true otherwise. Used before
    the Trainer exists, where trainer.is_global_zero is not available."""
    return "LOCAL_RANK" not in os.environ or int(os.environ["LOCAL_RANK"]) == 0


def trainer_kwargs(a, cuda):
    """Arguments for the Lightning Trainer (callbacks and logger are added in main)."""
    kwargs = {"accelerator": "gpu" if cuda else "cpu", "devices": 1, "max_epochs": a.epochs, "max_steps": a.max_steps,
              "precision": a.precision if cuda else 32, "accumulate_grad_batches": a.accum, "gradient_clip_val": 1.0,
              "log_every_n_steps": 25, "num_sanity_val_steps": 0, "enable_progress_bar": a.progress_bar}
    if cuda and a.gpus > 1:
        kwargs["devices"] = a.gpus
        kwargs["strategy"] = "ddp"
    if a.val_check_steps:
        kwargs["val_check_interval"] = a.val_check_steps
    return kwargs


def baseline_wer_from(results):
    """val_wer from what trainer.validate() returned (a list with one metrics dict), or None if it is not there."""
    if results and "val_wer" in results[0]:
        return float(results[0]["val_wer"])
    return None


def find_best_checkpoint(ckpt_dir):
    """The checkpoint with the lowest val_wer in its file name (best-epoch=0-val_wer=0.7831.ckpt), or None."""
    found = []
    for path in Path(ckpt_dir).glob("best-*.ckpt"):
        match = re.search(r"val_wer=(\d+\.\d+)", path.stem)
        if match:
            found.append((float(match.group(1)), path))
    return min(found)[1] if found else None


def progress_callback(pl, every=200):
    """A callback that prints one line at every validation (epoch, step, val_wer, val_loss) and every `every` batches
    (the training loss), so a log file shows the progress even without the progress bar."""

    class PrintProgress(pl.Callback):
        def on_validation_end(self, trainer, pl_module):
            metrics = trainer.callback_metrics
            if trainer.is_global_zero and not trainer.sanity_checking and "val_wer" in metrics:
                loss = f"{float(metrics['val_loss']):.2f}" if "val_loss" in metrics else "n/a"
                print(f"[validation] epoch {trainer.current_epoch} step {trainer.global_step}: "
                      f"val_wer {float(metrics['val_wer']):.4f} val_loss {loss}", flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.is_global_zero and batch_idx % every == 0:
                metrics = trainer.callback_metrics
                loss = f"{float(metrics['train_loss']):.3f}" if "train_loss" in metrics else "n/a"
                print(f"[train] epoch {trainer.current_epoch} batch {batch_idx} step {trainer.global_step}: loss {loss}", flush=True)

    return PrintProgress()


def load_pretrained(name_or_path, model_type="ctc"):
    """The NeMo model from a Hugging Face name or a local .nemo file (the tokenizer stays as it is)."""
    import nemo.collections.asr as nemo_asr

    cls = getattr(nemo_asr.models, MODEL_CLASSES[model_type])
    if str(name_or_path).endswith(".nemo"):
        return cls.restore_from(str(name_or_path), map_location="cpu")
    return cls.from_pretrained(name_or_path, map_location="cpu")


def load_best_weights(model, checkpoint_path):
    """Load the weights of the best checkpoint into the model. The checkpoint was written by this run seconds ago and holds
    a NeMo config object, which torch.load refuses in its default weights-only mode, so weights_only=False is needed."""
    import torch

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)


def freeze_bn_callback(pl):
    """A Lightning callback that puts every batch-norm layer in eval mode before each training batch, so the running
    statistics stay those of the pretrained model while the weights still train. It is done per batch because Lightning
    switches the model back to train mode after every mid-epoch validation."""

    class FreezeBatchNormStats(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            import torch

            for module in pl_module.modules():
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()

    return FreezeBatchNormStats()


def import_lightning():
    """NeMo 2.x uses the `lightning` package, older versions use `pytorch_lightning`."""
    try:
        import lightning.pytorch as pl
    except ImportError:
        import pytorch_lightning as pl
    return pl


def main(a):
    import torch
    from omegaconf import OmegaConf, open_dict

    if a.export_best:  # no training: turn the best checkpoint of a stopped run into best.nemo
        run_dir = config.RUNS_DIR / a.run_name
        best_ckpt = find_best_checkpoint(run_dir / "ckpt")
        assert best_ckpt, f"no best-*.ckpt checkpoint in {run_dir / 'ckpt'}"
        model = load_pretrained(a.pretrained, a.model_type)
        load_best_weights(model, best_ckpt)
        model.save_to(str(run_dir / "best.nemo"))
        print(f"Saved {run_dir / 'best.nemo'} from {best_ckpt.name}")
        return

    manifests = check_manifests(a.manifests)
    pl = import_lightning()
    pl.seed_everything(a.seed, workers=True)
    cuda = torch.cuda.is_available() and not a.cpu
    if cuda:
        check_gpus(a, torch.cuda.device_count())
    run_dir = config.RUNS_DIR / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hours, clips = manifest_hours(manifests["train"])
    if is_main_process():
        print(f"Run {a.run_name} ({a.model_type}): train {clips} clips, {hours:.1f} h | validation {manifest_hours(manifests['validation'])[1]} clips | "
              f"cuda {cuda} | gpus {a.gpus if cuda else 0} | effective batch {effective_batch(a)}", flush=True)

    model = load_pretrained(a.pretrained, a.model_type)
    if hasattr(model, "wer"):
        model.wer.log_prediction = False  # NeMo prints reference and prediction pairs for every validation batch
    model.setup_training_data(OmegaConf.create(train_ds_config(a, manifests["train"])))
    model.setup_validation_data(OmegaConf.create(val_ds_config(a, manifests["validation"])))

    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=str(run_dir / "ckpt"), monitor="val_wer", mode="min", save_top_k=1,
                                              filename="best-{epoch}-{val_wer:.4f}", save_weights_only=True)
    callbacks = [checkpoint, pl.callbacks.EarlyStopping(monitor="val_wer", mode="min", patience=a.patience),
                 progress_callback(pl)]
    if a.freeze_bn:
        callbacks.append(freeze_bn_callback(pl))
    logger = False
    if a.wandb:
        setup_wandb(a)
        logger = pl.loggers.WandbLogger(project=a.wandb_project, entity=a.wandb_entity, name=a.run_name, id=a.run_name,
                                        resume="allow", log_model=False)
    trainer = pl.Trainer(callbacks=callbacks, logger=logger, enable_checkpointing=True, **trainer_kwargs(a, cuda))
    model.set_trainer(trainer)
    with open_dict(model.cfg):
        model.cfg.optim = OmegaConf.create(optim_config(a))
    model.setup_optimization(OmegaConf.create(optim_config(a)))

    baseline_wer = None
    if not a.skip_baseline:  # the pretrained model on the validation split, so the fine-tuning gain can be read
        baseline_wer = baseline_wer_from(trainer.validate(model))
        if trainer.is_global_zero:
            print(f"Validation WER of the pretrained model, before any training: {baseline_wer}")
    t0 = time.time()
    trainer.fit(model)
    minutes = (time.time() - t0) / 60
    if not trainer.is_global_zero:  # the other DDP processes are done: only the main one writes best.nemo and summary.json
        return

    best_path = checkpoint.best_model_path
    if best_path:  # the best validation WER, not the last epoch
        load_best_weights(model, best_path)
    else:
        print("WARNING: no validation ran, saving the final weights")
    out = run_dir / "best.nemo"
    model.save_to(str(out))
    best_wer = float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None
    summary = {"args": vars(a), "git_commit": git_commit(), "train_hours": round(hours, 2), "baseline_val_wer": baseline_wer, "best_val_wer": best_wer,
               "epochs_run": trainer.current_epoch, "steps": trainer.global_step, "train_minutes": round(minutes, 1),
               "best_checkpoint": best_path}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nValidation WER: before training {baseline_wer}, best {best_wer}, after {trainer.current_epoch} epochs ({minutes:.0f} min). Saved {out}")
    print(f"Score it with: python src/zero_shot.py nemo-{a.model_type}-ft --split validation --all  and  --split test --all")


if __name__ == "__main__":
    main(parse_args())
