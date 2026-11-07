# Fine-tune the Kinyarwanda w2v-BERT 2.0 CTC model on the CDLI stuttering data (train split only).
# Checkpoints are chosen on the validation split. The test split is only used at the end (--eval_test).
# Never trains on `extra`, and the script stops if a speaker is in train and in any other split.
# Targets are verbatim (stutter repetitions kept). Resumes from the last checkpoint if the run folder has one.
# Usage: pixi run python src/finetune_w2vbert.py --run_name w2vbert-ky-ft [--epochs 5] [--eval_test]
#        [--hub_model_id user/repo]  (uploads checkpoints to a private Hugging Face repo as they are saved)
#        Quick checks: --smoke --cpu --max_steps 4 --eval_steps 2 --batch 2 --accum 1 --workers 0
# Two GPUs (Kaggle T4 x2): torchrun --nproc_per_node 2 src/finetune_w2vbert.py ... (one process per GPU).
#        The accumulation steps then shrink so the effective batch stays at --effective_batch (default 16).
# New session with an empty disk: python src/finetune_w2vbert.py --run_name X --hub_model_id user/repo --fetch_only
# Tracking: add --wandb to log numbers (no transcripts or audio) to Weights and Biases. Needs WANDB_API_KEY in .env or Secrets.
#        The run name is the wandb run id, so use a new --run_name for every experiment. A resumed run continues its wandb run.
import argparse
import json
import numbers
import os
import re
import subprocess
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import torch

import config
import scoring
import train_data

BASE_MODEL = "badrex/w2v-bert-2.0-kinyarwanda-asr"


def decode_ids(logits, tokenizer):
    """Greedy CTC decode of a batch of logits. Positions the trainer padded with -100 count as blank."""
    ids = np.argmax(logits, axis=-1)
    ids[(logits == -100).all(axis=-1)] = tokenizer.pad_token_id
    return tokenizer.batch_decode(ids)


def word_char_error(predictions, references):
    """WER and CER (fractions) after the Whisper normaliser. Clips with an empty reference are skipped."""
    pairs = [(scoring.normalise(r), scoring.normalise(p)) for r, p in zip(references, predictions)]
    pairs = [(r, p) for r, p in pairs if r]
    refs, preds = [r for r, _ in pairs], [p for _, p in pairs]
    return {"wer": jiwer.wer(refs, preds), "cer": jiwer.cer(refs, preds)}


def make_compute_metrics(tokenizer):
    def compute(pred):
        labels = np.array(pred.label_ids)
        labels[labels == -100] = tokenizer.pad_token_id
        return word_char_error(decode_ids(pred.predictions, tokenizer),
                               tokenizer.batch_decode(labels, group_tokens=False))
    return compute


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="w2vbert-ky-ft")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides epochs (use for the pilot)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=4, help="clips per step on the device")
    ap.add_argument("--effective_batch", type=int, default=16,
                    help="clips per optimiser step over all GPUs; accumulation steps are worked out from it")
    ap.add_argument("--accum", type=int, default=None,
                    help="gradient accumulation steps. Overrides the value worked out from --effective_batch")
    ap.add_argument("--warmup", type=float, default=0.1, help="share of steps used for warm-up")
    ap.add_argument("--eval_steps", type=int, default=500, help="evaluate and save a checkpoint this often")
    ap.add_argument("--patience", type=int, default=4, help="stop after this many evaluations with no gain")
    ap.add_argument("--mask_time_prob", type=float, default=0.05, help="SpecAugment time masking")
    ap.add_argument("--seed", type=int, default=42, help="random seed (repeat a run with other seeds to measure run-to-run noise)")
    ap.add_argument("--workers", type=int, default=2, help="data loader workers (audio decoding)")
    ap.add_argument("--max_train_clips", type=int, default=None)
    ap.add_argument("--max_eval_clips", type=int, default=None)
    ap.add_argument("--max_test_clips", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="read one shard per split (small download)")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU")
    ap.add_argument("--eval_test", action="store_true", help="score the best model on the test split at the end")
    ap.add_argument("--hub_model_id", default=None,
                    help="push checkpoints to this PRIVATE Hugging Face repo, e.g. user/w2vbert-ky-ft (needs a write token)")
    ap.add_argument("--wandb", action="store_true",
                    help="log numbers (no transcripts or audio) to Weights and Biases. Needs WANDB_API_KEY")
    ap.add_argument("--wandb_project", default="kinyarwanda-nss-sprint")
    ap.add_argument("--wandb_entity", default=None,
                    help="wandb team or user (default: WANDB_ENTITY from .env or Secrets, else your default entity)")
    ap.add_argument("--fetch_only", action="store_true",
                    help="download last-checkpoint/ from --hub_model_id into the run folder (if it has none), then exit")
    return ap.parse_args(argv)


def report_to(a):
    """TrainingArguments report_to: wandb only when asked for."""
    return "wandb" if a.wandb else "none"


def git_commit():
    """Short hash of the code that is running, or "unknown" outside a git checkout."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def setup_wandb(a):
    """Set the wandb environment for this run. Does nothing unless --wandb. The run id is the run name, so a run
    resumed after a disconnect continues the same wandb run. Checkpoints are never uploaded to wandb."""
    if not a.wandb:
        return
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", a.run_name), f"--run_name {a.run_name!r} cannot be a wandb run id"
    key = config.get_secret("WANDB_API_KEY")
    assert key, "--wandb needs WANDB_API_KEY in .env, Colab Secrets or Kaggle Secrets"
    entity = a.wandb_entity or config.get_secret("WANDB_ENTITY")
    os.environ.update({"WANDB_API_KEY": key, "WANDB_PROJECT": a.wandb_project, "WANDB_RUN_ID": a.run_name,
                       "WANDB_NAME": a.run_name, "WANDB_RESUME": "allow", "WANDB_LOG_MODEL": "false",
                       "WANDB_WATCH": "false"})
    if entity:
        os.environ["WANDB_ENTITY"] = entity


def init_wandb(a):
    """Start the wandb run on the main process, with our settings in its config. Trainer then logs into it."""
    import wandb

    wandb.init(config={"git_commit": git_commit(), "world_size": world_size(), "effective_batch": a.effective_batch,
                       "script_args": vars(a)})


def numeric_summary(values, prefix):
    """The numbers of a summary dict as {prefix/name: value}. Text and None are left out."""
    return {f"{prefix}/{k}": v for k, v in values.items() if isinstance(v, numbers.Number)}


def world_size():
    """Number of training processes. torchrun sets WORLD_SIZE. 1 when run with plain python."""
    return int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1


def resolve_accum(a, world=None):
    """Gradient accumulation steps so that batch x accum x processes equals --effective_batch."""
    if a.accum is not None:
        return a.accum
    world = world or world_size()
    per_step = a.batch * world
    assert a.effective_batch % per_step == 0, (
        f"--effective_batch {a.effective_batch} is not a multiple of batch {a.batch} x {world} processes")
    return a.effective_batch // per_step


def find_resume_checkpoint(output_dir):
    """The checkpoint to resume from: the newest checkpoint-N folder, else last-checkpoint/ (from the Hub)."""
    from transformers.trainer_utils import get_last_checkpoint

    local = get_last_checkpoint(str(output_dir))
    if local:
        return local
    hub_copy = Path(output_dir) / "last-checkpoint"
    return str(hub_copy) if hub_copy.is_dir() else None


def fetch_last_checkpoint(repo_id, output_dir):
    """Download last-checkpoint/ from the Hub repo into the run folder, unless the folder already has a
    checkpoint. Returns True if something was downloaded. Needs a read token, the repo is private."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    if find_resume_checkpoint(output_dir):
        print(f"{output_dir} already has a checkpoint, nothing to download")
        return False
    try:
        snapshot_download(repo_id, allow_patterns=["last-checkpoint/*"], local_dir=str(output_dir))
    except RepositoryNotFoundError:
        print(f"Hub repo {repo_id} not found, starting a new run")
        return False
    found = (Path(output_dir) / "last-checkpoint").is_dir()
    print(f"Downloaded last-checkpoint/ from {repo_id}" if found else f"{repo_id} has no last-checkpoint/, starting a new run")
    return found


def hub_args(a):
    """TrainingArguments options for pushing to the Hub. Empty unless --hub_model_id is given."""
    if not a.hub_model_id:
        return {}
    # "checkpoint" also uploads the last checkpoint folder (with optimizer state) so a run can be resumed elsewhere
    return {"push_to_hub": True, "hub_model_id": a.hub_model_id, "hub_strategy": "checkpoint",
            "hub_private_repo": True}


def check_weights_file(folder):
    """True if `folder` has a weights file that from_pretrained can find. Otherwise print what is there."""
    folder = Path(folder)
    names = sorted(p.name for p in folder.glob("*"))
    ok = any(n in names for n in ("model.safetensors", "model.safetensors.index.json",
                                  "pytorch_model.bin", "pytorch_model.bin.index.json"))
    if not ok:
        found = [n for n in names if n.endswith((".safetensors", ".bin"))]
        print(f"WARNING: {folder} has no model.safetensors or index file, from_pretrained will not load it. Weight files: {found}")
    return ok


def build_training_args(a, output_dir, fp16):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=resolve_accum(a), learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        warmup_steps=a.warmup, lr_scheduler_type="linear", weight_decay=0.0, fp16=fp16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps", save_steps=a.eval_steps,
        save_total_limit=3, load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        logging_steps=25, report_to=report_to(a), remove_unused_columns=False, dataloader_num_workers=a.workers,
        eval_accumulation_steps=8, use_cpu=a.cpu, seed=a.seed, label_names=["labels"],
        # two GPUs: masked_spec_embed gets no gradient in a step with no SpecAugment mask, and DDP fails without this
        ddp_find_unused_parameters=True, **hub_args(a))


def peak_memory_callback():
    from transformers import TrainerCallback

    class PeakMemory(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None and torch.cuda.is_available():
                logs["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    return PeakMemory()


def evaluate_test(trainer, processor, a, run_name):
    """Score the final model on the test split with the same scoring as the zero-shot runs."""
    import data
    import zero_shot

    ds = train_data.load_split("test", smoke=a.smoke, max_clips=a.max_test_clips)
    out = trainer.predict(train_data.SpeechDataset(ds, processor.tokenizer))  # every process must take part
    if not trainer.is_world_process_zero():
        return
    preds = decode_ids(out.predictions, processor.tokenizer)
    df = pd.DataFrame({"audio_id": ds["audio_id"], "speaker_id": [s.strip() for s in ds["speaker_id"]],
                       "prompt_type": ds["prompt_type"], "audio_length": ds["audio_length"],
                       "reference": ds["transcription"], "prediction": preds, "prediction_raw": preds,
                       "loop_fixed": False, "seconds": out.metrics["test_runtime"] / len(ds)})
    out_dir = config.RESULTS_DIR / ("finetune_smoke" if a.smoke else "finetune")  # smoke output stays apart
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{run_name}_test.csv", index=False)

    scored = scoring.prepare(df).merge(data.load_speaker_metadata("ky"), on="speaker_id", how="left")
    kinds = scoring.by_prompt_type(scored)
    summary = zero_shot.make_summary(run_name, scored, kinds, "cuda" if torch.cuda.is_available() else "cpu", None, "test")
    print("\nTest split, best checkpoint:\n" + "\n".join(f"  {k}: {v}" for k, v in summary.items()))
    print("\nBy prompt type:\n" + kinds.to_string())
    print("\nUtterance WER by severity, speaker-averaged:\n" + scoring.by_severity(scored).to_string())
    if not a.smoke:  # a smoke run must not add a row to the real summary table
        zero_shot.update_summary(zero_shot.SUMMARY_CSV, summary)
        print(f"\nSummary: {zero_shot.SUMMARY_CSV}")
    print(f"Clips: {out_dir / f'{run_name}_test.csv'}")
    if a.wandb:
        import wandb

        if wandb.run is not None:  # Trainer may already have closed the run
            wandb.run.summary.update(numeric_summary(summary, "test"))


def main(a):
    from transformers import AutoModelForCTC, AutoProcessor, EarlyStoppingCallback, Trainer, set_seed

    config.hf_login()
    setup_wandb(a)
    set_seed(a.seed)
    output_dir = config.RUNS_DIR / a.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if a.fetch_only:
        assert a.hub_model_id, "--fetch_only needs --hub_model_id"
        fetch_last_checkpoint(a.hub_model_id, output_dir)
        return
    if torch.cuda.device_count() > 1 and not a.cpu and "WORLD_SIZE" not in os.environ:
        print("WARNING: several GPUs but not started with torchrun. Trainer would use DataParallel, which is slow. "
              "Use: torchrun --nproc_per_node 2 src/finetune_w2vbert.py ...")

    speakers = train_data.split_speakers()  # speaker rule: no overlap, and `extra` is never loaded
    train_data.check_no_overlap(speakers["train"], {k: v for k, v in speakers.items() if k != "train"})
    print(f"Speaker check passed: {len(speakers['train'])} train speakers, none in dev, test or extra")

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    train_ds = train_data.load_split("train", smoke=a.smoke, max_clips=a.max_train_clips)
    eval_ds = train_data.load_split("validation", smoke=a.smoke, max_clips=a.max_eval_clips)
    hours = sum(train_ds["audio_length"]) / 3600
    print(f"Train: {len(train_ds)} clips, {hours:.1f} h | Validation: {len(eval_ds)} clips | Run folder: {output_dir}")

    model = AutoModelForCTC.from_pretrained(
        BASE_MODEL, ctc_loss_reduction="mean", ctc_zero_infinity=True, mask_time_prob=a.mask_time_prob,
        mask_time_length=10, layerdrop=0.0, hidden_dropout=0.0, attention_dropout=0.0, feat_proj_dropout=0.0)
    fp16 = torch.cuda.is_available() and not a.cpu
    targs = build_training_args(a, output_dir, fp16)
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_data.SpeechDataset(train_ds, processor.tokenizer),
        eval_dataset=train_data.SpeechDataset(eval_ds, processor.tokenizer),
        data_collator=train_data.CtcCollator(processor.feature_extractor),
        compute_metrics=make_compute_metrics(processor.tokenizer), processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience), peak_memory_callback()])

    if a.wandb and trainer.is_world_process_zero():
        init_wandb(a)
    last = find_resume_checkpoint(output_dir)
    print(f"Resuming from {last}" if last else "Starting a new run")
    trainer.train(resume_from_checkpoint=last)

    best = output_dir / "best"
    trainer.save_model(str(best))  # the best checkpoint by validation WER (load_best_model_at_end)
    main_process = trainer.is_world_process_zero()  # with two GPUs only process 0 writes files
    if main_process:
        processor.save_pretrained(str(best))
        check_weights_file(best)
    if a.hub_model_id:
        trainer.push_to_hub(commit_message="best model by validation WER")
    final = trainer.evaluate()  # every process must take part
    if main_process:
        (output_dir / "summary.json").write_text(json.dumps({"args": vars(a), "validation": final,
                                                             "log": trainer.state.log_history}, indent=1))
        print(f"\nBest model saved to {best}\nValidation: {final}")
    if a.eval_test:
        evaluate_test(trainer, processor, a, a.run_name)
    if a.wandb and main_process:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main(parse_args())
