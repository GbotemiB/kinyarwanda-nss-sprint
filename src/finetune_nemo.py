# Fine-tune the NeMo Conformer-CTC Kinyarwanda model (about 120M parameters) on the CDLI train split.
# Needs the nemo_toolkit package, so run it on Colab or Linux (see notebooks/colab_nemo_ctc.ipynb), not on the Mac.
# Data: NeMo manifests from src/make_nemo_manifests.py (train.json and validation.json). The checkpoint is chosen on
# validation WER. The test split is not touched here: score it afterwards with
#   python src/zero_shot.py nemo-ctc-ft --split test --all      (and --split validation)
# which writes the same per-clip CSV and CDLI-style summary as every other model.
# Writes runs/<run name>/best.nemo and summary.json. Never trains on `extra`.
# Usage: python src/finetune_nemo.py --run_name nemo-ctc-ft --manifests /content/nemo_data [--epochs 10] [--wandb]
#        Quick check: --max_steps 20 --epochs 1 --batch 4 --accum 1 --workers 2
import argparse
import json
import time
from pathlib import Path

import config
from finetune_w2vbert import git_commit, setup_wandb

PRETRAINED = "nvidia/stt_rw_conformer_ctc_large"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="nemo-ctc-ft", help="the registry entry nemo-ctc-ft expects this name")
    ap.add_argument("--manifests", default=str(config.ROOT / "data" / "nemo"), help="folder with train.json and validation.json")
    ap.add_argument("--pretrained", default=PRETRAINED, help="Hugging Face name or a local .nemo file")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides epochs (use for quick checks)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8, help="clips per step on the GPU")
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = batch x accum)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_duration", type=float, default=30.0, help="longer clips are skipped")
    ap.add_argument("--patience", type=int, default=3, help="stop after this many validations with no gain")
    ap.add_argument("--val_check_steps", type=int, default=None, help="validate every this many batches (default: every epoch)")
    ap.add_argument("--freeze_bn", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the batch-norm statistics of the pretrained model fixed (default on: with small batches they got "
                         "overwritten and validation WER doubled in 16 steps). Use --no-freeze_bn to turn it off")
    ap.add_argument("--skip_baseline", action="store_true", help="do not measure the validation WER of the pretrained model first")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--wandb", action="store_true", help="log numbers only to Weights and Biases (needs WANDB_API_KEY)")
    ap.add_argument("--wandb_project", default="kinyarwanda-nss-sprint")
    ap.add_argument("--wandb_entity", default=None)
    return ap.parse_args(argv)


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


def trainer_kwargs(a, cuda):
    """Arguments for the Lightning Trainer (callbacks and logger are added in main)."""
    kwargs = {"accelerator": "gpu" if cuda else "cpu", "devices": 1, "max_epochs": a.epochs, "max_steps": a.max_steps,
              "precision": "16-mixed" if cuda else 32, "accumulate_grad_batches": a.accum, "gradient_clip_val": 1.0,
              "log_every_n_steps": 25, "num_sanity_val_steps": 0, "enable_progress_bar": True}
    if a.val_check_steps:
        kwargs["val_check_interval"] = a.val_check_steps
    return kwargs


def baseline_wer_from(results):
    """val_wer from what trainer.validate() returned (a list with one metrics dict), or None if it is not there."""
    if results and "val_wer" in results[0]:
        return float(results[0]["val_wer"])
    return None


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
    import nemo.collections.asr as nemo_asr
    import torch
    from omegaconf import OmegaConf, open_dict

    manifests = check_manifests(a.manifests)
    pl = import_lightning()
    cuda = torch.cuda.is_available() and not a.cpu
    run_dir = config.RUNS_DIR / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    hours, clips = manifest_hours(manifests["train"])
    print(f"Run {a.run_name}: train {clips} clips, {hours:.1f} h | validation {manifest_hours(manifests['validation'])[1]} clips | "
          f"cuda {cuda} | effective batch {a.batch * a.accum}")

    cls = nemo_asr.models.EncDecCTCModelBPE
    model = (cls.restore_from(a.pretrained, map_location="cpu") if a.pretrained.endswith(".nemo")
             else cls.from_pretrained(a.pretrained, map_location="cpu"))  # the tokenizer stays as it is
    if hasattr(model, "wer"):
        model.wer.log_prediction = False  # NeMo prints reference and prediction pairs for every validation batch
    model.setup_training_data(OmegaConf.create(train_ds_config(a, manifests["train"])))
    model.setup_validation_data(OmegaConf.create(val_ds_config(a, manifests["validation"])))

    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=str(run_dir / "ckpt"), monitor="val_wer", mode="min", save_top_k=1,
                                              filename="best-{epoch}-{val_wer:.4f}", save_weights_only=True)
    callbacks = [checkpoint, pl.callbacks.EarlyStopping(monitor="val_wer", mode="min", patience=a.patience)]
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
        print(f"Validation WER of the pretrained model, before any training: {baseline_wer}")
    t0 = time.time()
    trainer.fit(model)
    minutes = (time.time() - t0) / 60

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
    print("Score it with: python src/zero_shot.py nemo-ctc-ft --split validation --all  and  --split test --all")


if __name__ == "__main__":
    main(parse_args())
