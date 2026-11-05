# Personalisation pilot: adapt the fine-tuned w2v-BERT to one speaker at a time with that speaker's `extra` clips,
# and score the same speaker's dev or test clips before and after.
# Rules (CLAUDE.md section 4): `extra` is used only here, for the speakers it belongs to. Tune the recipe on the dev
# speakers first. The test split needs --final. Every speaker starts again from the same base weights.
# Results (all CDLI-style scores, with the plain-text predictions) go to results/personalise/<run name>/.
# Usage: python src/personalise_w2vbert.py --run_name pers-dev-a --eval_split dev [--speakers RW001 RW005]
#        [--mode full|top] [--top_layers 4] [--n_adapt 50] [--epochs 5] [--lr 1e-5]
#        Quick check: --smoke --cpu --epochs 1 --batch 1 --accum 1 --workers 0 --n_adapt 4 --max_eval_clips 4
import argparse
import random
import tempfile
import time
from pathlib import Path

import jiwer
import pandas as pd
import torch

import config
import data
import scoring
import train_data
from finetune_w2vbert import decode_ids, world_size

BASE_HUB = "oluwagbotty/w2vbert-ky-ft-3ep"  # private Hub repo with best/ (the best checkpoint by dev WER)
SPLIT_NAMES = {"dev": "validation", "test": "test"}  # the name used in the parquet files
METRIC_PREFIXES = ("WER_cdli", "CER_cdli", "utt_WER_cdli")


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--eval_split", choices=list(SPLIT_NAMES), default="dev")
    ap.add_argument("--final", action="store_true", help="needed for the test split: tune on dev speakers first")
    ap.add_argument("--speakers", nargs="+", default=None, help="default: every speaker that is in extra and in the eval split")
    ap.add_argument("--base", default=str(config.RUNS_DIR / "w2vbert-ky-ft-3ep" / "best"),
                    help="folder with the weights to adapt from")
    ap.add_argument("--base_hub", default=BASE_HUB,
                    help="if --base has no weights, best/ of this Hub repo is downloaded into its parent folder")
    ap.add_argument("--mode", choices=["full", "top"], default="full", help="full: all weights. top: last layers and the output head")
    ap.add_argument("--top_layers", type=int, default=4, help="encoder layers trained in --mode top")
    ap.add_argument("--n_adapt", type=int, default=None, help="adaptation clips per speaker (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="which clips --n_adapt picks. Smaller n is a subset of larger n")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.1, help="share of steps used for warm-up")
    ap.add_argument("--mask_time_prob", type=float, default=0.05, help="SpecAugment time masking")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_eval_clips", type=int, default=None, help="score only this many clips per speaker (quick checks)")
    ap.add_argument("--smoke", action="store_true", help="read one shard per split (small download)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no_resume", action="store_true", help="redo speakers that already have result files")
    return ap.parse_args(argv)


def check_args(a):
    if a.eval_split == "test":
        assert a.final, "the test split is only for the final run: tune the recipe on dev speakers, then add --final"
    assert a.n_adapt is None or a.n_adapt > 0, "--n_adapt must be positive"
    assert a.mode == "full" or a.top_layers > 0, "--top_layers must be positive"
    assert world_size() == 1, "run this with plain python on one GPU, not torchrun"


def adaptation_indices(n_available, n_adapt, seed=0):
    """Which clips adapt the model: a seeded shuffle, then the first n_adapt (all if None).
    A smaller n_adapt is always a subset of a larger one, so the sizes can be compared fairly."""
    order = list(range(n_available))
    random.Random(seed).shuffle(order)
    return order if n_adapt is None else order[:n_adapt]


def trainable_parameter_names(names, mode, top_layers, num_layers):
    """Parameter names to train. full: all of them. top: the last `top_layers` encoder layers and the output head."""
    if mode == "full":
        return list(names)
    keep = [f".encoder.layers.{i}." for i in range(num_layers - top_layers, num_layers)]
    return [n for n in names if n.startswith("lm_head") or any(k in "." + n for k in keep)]


def freeze_for_mode(model, mode, top_layers):
    """Set requires_grad for the chosen mode. Returns how many parameter tensors are trained."""
    keep = set(trainable_parameter_names([n for n, _ in model.named_parameters()], mode, top_layers,
                                         model.config.num_hidden_layers))
    assert keep, "no trainable parameters"
    for name, param in model.named_parameters():
        param.requires_grad = name in keep
    return len(keep)


def speaker_metrics(frame):
    """CDLI-style scores for the clips of one speaker (a frame from scoring.prepare), in percent. WER_cdli and
    CER_cdli are pooled, utt_WER_cdli is the mean of per-utterance WER capped at 1. Pooled WER is also given per prompt type."""
    refs, preds = list(frame["ref_c"]), list(frame["pred_c"])
    out = {"utts": len(frame), "WER_cdli": round(jiwer.wer(refs, preds) * 100, 1),
           "CER_cdli": round(jiwer.cer(refs, preds) * 100, 1), "utt_WER_cdli": round(frame["utt_wer_c"].mean() * 100, 1)}
    for kind, group in frame.groupby("prompt_type"):
        short = kind.split()[0]  # "text prompt" -> "text"
        out[f"utts_{short}"] = len(group)
        out[f"WER_cdli_{short}"] = round(jiwer.wer(list(group["ref_c"]), list(group["pred_c"])) * 100, 1)
    return out


def compare(summary):
    """summary has one row per speaker and phase ("before" or "after"). Returns the per-speaker change in points
    (after minus before, negative is better) for every CDLI-style column."""
    cols = [c for c in summary.columns if c.startswith(METRIC_PREFIXES)]
    before = summary[summary["phase"] == "before"].set_index("speaker_id")[cols]
    after = summary[summary["phase"] == "after"].set_index("speaker_id")[cols]
    return (after - before.reindex(after.index)).round(1)


def print_comparison(summary):
    change = compare(summary)
    before = summary[summary["phase"] == "before"].set_index("speaker_id")
    after = summary[summary["phase"] == "after"].set_index("speaker_id")
    show = ["WER_cdli", "CER_cdli", "utt_WER_cdli", "WER_cdli_text", "WER_cdli_picture"]
    show = [c for c in show if c in change.columns]
    table = pd.concat({"before": before[show], "after": after[show], "change": change[show]}, axis=1)
    print("\nPer speaker (CDLI-style, percent, change = after minus before, negative is better):")
    print(table.to_string())
    print("\nSpeaker-averaged change (points):", change[show].mean().round(2).to_dict())
    print("Speakers improved on WER_cdli:", int((change["WER_cdli"] < 0).sum()), "of", len(change))


def ensure_base(a):
    """Folder with the base weights. Downloads best/ from the Hub repo if the folder has none."""
    base = Path(a.base)
    if not (base / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download(a.base_hub, allow_patterns=["best/*"], local_dir=str(base.parent))
    assert (base / "model.safetensors").exists(), f"no weights in {base}"
    return base


def build_training_args(a, output_dir, fp16):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, num_train_epochs=a.epochs, warmup_steps=a.warmup,
        lr_scheduler_type="linear", weight_decay=0.0, fp16=fp16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, eval_strategy="no", save_strategy="no",
        logging_steps=10, report_to="none", remove_unused_columns=False, dataloader_num_workers=a.workers,
        eval_accumulation_steps=8, use_cpu=a.cpu, seed=42, label_names=["labels"])


def predict_frame(trainer, tokenizer, ds):
    """Greedy predictions for a dataset, in the per-clip format of the zero-shot CSVs."""
    t0 = time.time()
    out = trainer.predict(train_data.SpeechDataset(ds, tokenizer))
    preds = decode_ids(out.predictions, tokenizer)
    return pd.DataFrame({"audio_id": ds["audio_id"], "speaker_id": [s.strip() for s in ds["speaker_id"]],
                         "prompt_type": ds["prompt_type"], "audio_length": ds["audio_length"],
                         "reference": ds["transcription"], "prediction": preds, "prediction_raw": preds,
                         "loop_fixed": False, "seconds": (time.time() - t0) / len(ds)})


def phase_rows(speaker, severity, phase, frame, n_adapt):
    scored = scoring.prepare(frame)
    return {"speaker_id": speaker, "severity": severity, "phase": phase, "n_adapt": n_adapt,
            **speaker_metrics(scored)}


def main(a):
    from transformers import AutoModelForCTC, AutoProcessor, Trainer, set_seed

    check_args(a)
    config.hf_login()
    set_seed(42)
    base = ensure_base(a)
    out_dir = config.RESULTS_DIR / "personalise" / a.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    extra = train_data.load_split("extra", smoke=a.smoke)
    eval_ds = train_data.load_split(SPLIT_NAMES[a.eval_split], smoke=a.smoke)
    extra_speakers = {s.strip() for s in extra["speaker_id"]}
    eval_speakers = {s.strip() for s in eval_ds["speaker_id"]}
    speakers = a.speakers or sorted(extra_speakers & eval_speakers)
    for s in speakers:
        assert s in extra_speakers and s in eval_speakers, f"{s} must be in extra and in the {a.eval_split} split"
    train_speakers = train_data.split_speakers()["train"]  # the base model never saw these speakers
    train_data.check_no_overlap(train_speakers, {"extra": extra_speakers, a.eval_split: eval_speakers})
    severity = data.load_speaker_metadata("ky").set_index("speaker_id")["severity"]
    print(f"Run {a.run_name}: {len(speakers)} speakers {speakers} | mode {a.mode} | n_adapt {a.n_adapt} | "
          f"epochs {a.epochs} | lr {a.lr} | eval split {a.eval_split}")

    processor = AutoProcessor.from_pretrained(base)
    model = AutoModelForCTC.from_pretrained(
        base, ctc_loss_reduction="mean", ctc_zero_infinity=True, mask_time_prob=a.mask_time_prob, mask_time_length=10,
        layerdrop=0.0, hidden_dropout=0.0, attention_dropout=0.0, feat_proj_dropout=0.0)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}  # every speaker starts from these
    fp16 = torch.cuda.is_available() and not a.cpu
    targs = build_training_args(a, tempfile.mkdtemp(prefix="personalise_"), fp16)  # scratch folder, nothing is saved

    rows = []
    for speaker in speakers:
        before_csv, after_csv = out_dir / f"{speaker}_before.csv", out_dir / f"{speaker}_after.csv"
        if before_csv.exists() and after_csv.exists() and not a.no_resume:
            print(f"{speaker}: result files found, skipping (use --no_resume to redo)")
            before = pd.read_csv(before_csv, keep_default_na=False)
            after = pd.read_csv(after_csv, keep_default_na=False)
            n_used = None
        else:
            ex = train_data.filter_speaker(extra, speaker)
            n_used = len(ex) if a.n_adapt is None else min(a.n_adapt, len(ex))
            ex = ex.select(adaptation_indices(len(ex), a.n_adapt, a.seed))
            ev = train_data.filter_speaker(eval_ds, speaker)
            if a.max_eval_clips:  # for quick checks: the first clips of this speaker
                ev = ev.select(range(min(a.max_eval_clips, len(ev))))
            model.load_state_dict(base_state)  # back to the base weights
            trained = freeze_for_mode(model, a.mode, a.top_layers)
            print(f"{speaker}: adapting on {len(ex)} extra clips ({trained} trainable tensors), scoring {len(ev)} {a.eval_split} clips")
            trainer = Trainer(model=model, args=targs, train_dataset=train_data.SpeechDataset(ex, processor.tokenizer),
                              data_collator=train_data.CtcCollator(processor.feature_extractor), processing_class=processor)
            before = predict_frame(trainer, processor.tokenizer, ev)
            trainer.train()
            after = predict_frame(trainer, processor.tokenizer, ev)
            before.to_csv(before_csv, index=False)
            after.to_csv(after_csv, index=False)
        sev = severity[speaker] if speaker in severity.index else None
        rows.append(phase_rows(speaker, sev, "before", before, n_used))
        rows.append(phase_rows(speaker, sev, "after", after, n_used))
        print(f"{speaker}: WER_cdli {rows[-2]['WER_cdli']} -> {rows[-1]['WER_cdli']}")

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print_comparison(summary)
    print(f"\nFiles: {out_dir}")


if __name__ == "__main__":
    main(parse_args())
