# Fine-tune a Whisper model (all weights) on the CDLI train split of one language. Checkpoints are chosen on the validation
# split (WER after the Whisper normaliser). The test split is not touched here: score the saved model afterwards with
#   python src/zero_shot.py <registry name> --language en --split validation --all   (and --split test --all)
# which uses the same greedy decoding, 444-token limit and loop fix as every other model, and writes WER and CER.
# Never trains on `extra`, and stops if a speaker is in train and in any other split.
# Targets are the original transcripts (case and punctuation kept); scoring normalises both sides.
# Writes runs/<run name>/best (model and processor) and summary.json. Resumes from the last checkpoint in the run folder.
# Usage: python src/finetune_whisper.py --run_name whisper-small-en-ft --base openai/whisper-small --language en [--wandb]
#        [--hub_model_id user/repo]  (uploads checkpoints to a PRIVATE Hugging Face repo as they are saved)
#        Quick check: --smoke --max_steps 4 --eval_steps 2 --max_train_clips 16 --max_eval_clips 8 --batch 2 --cpu
import argparse
import json
from dataclasses import dataclass

import numpy as np
import torch

import config
import train_data
from finetune_w2vbert import (fetch_last_checkpoint, find_resume_checkpoint, git_commit, hub_args, peak_memory_callback, report_to,
                              setup_wandb, word_char_error)
from make_sample import decode_audio

SR = 16000
MAX_LABEL_TOKENS = 444  # Whisper's 448 decoder positions minus the 4 prompt tokens; longer targets are cut


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True, help="also the wandb run id and the runs/ folder name")
    ap.add_argument("--base", required=True, help="Hugging Face name of the Whisper model to start from")
    ap.add_argument("--language", choices=["ky", "en"], default="en", help="dataset; also the Whisper language token (ky decodes as sw)")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--max_steps", type=int, default=-1, help="overrides epochs (quick checks)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16, help="clips per step on the device")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--eval_steps", type=int, default=200, help="evaluate and save a checkpoint this often")
    ap.add_argument("--patience", type=int, default=3, help="stop after this many evaluations with no gain")
    ap.add_argument("--eval_max_tokens", type=int, default=225, help="token limit while choosing checkpoints (keeps loops cheap)")
    ap.add_argument("--gradient_checkpointing", action="store_true", help="less GPU memory, slower")
    ap.add_argument("--seed", type=int, default=42, help="random seed (repeat a run with other seeds to measure run-to-run noise)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_train_clips", type=int, default=None)
    ap.add_argument("--max_eval_clips", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="read one shard per split (small download)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--hub_model_id", default=None, help="PRIVATE Hugging Face repo for checkpoints (needs a write token)")
    ap.add_argument("--wandb", action="store_true", help="log numbers only (no transcripts or audio). Needs WANDB_API_KEY")
    ap.add_argument("--wandb_project", default="kinyarwanda-nss-sprint")
    ap.add_argument("--wandb_entity", default=None)
    ap.add_argument("--fetch_only", action="store_true", help="download last-checkpoint/ from --hub_model_id, then exit")
    return ap.parse_args(argv)


def whisper_language(language):
    """The Whisper language token: CDLI decodes Kinyarwanda with Swahili (sw), English is en."""
    return "sw" if language == "ky" else "en"


def label_ids(tokenizer, text):
    """Token ids of a target: the language and task prompt, the text, end of text. Cut to MAX_LABEL_TOKENS, keeping the end token."""
    ids = tokenizer(str(text).strip()).input_ids
    if len(ids) > MAX_LABEL_TOKENS:
        ids = ids[:MAX_LABEL_TOKENS - 1] + [ids[-1]]
    return ids


class WhisperDataset(torch.utils.data.Dataset):
    """Decodes the audio of one clip when it is needed (keeps memory low) and returns log-mel features and target ids."""

    def __init__(self, ds, processor):
        self.ds, self.processor = ds, processor

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[i]
        audio = decode_audio(row["audio"]["bytes"])
        feats = self.processor.feature_extractor(audio, sampling_rate=SR).input_features[0]
        return {"input_features": feats, "labels": label_ids(self.processor.tokenizer, row["transcription"])}


@dataclass
class WhisperCollator:
    """Stacks the features (all padded to 30 s by the feature extractor) and pads the targets with -100, which the loss
    ignores. The decoder start token is removed from the targets when every target has it, as the model adds it again."""

    decoder_start_token_id: int
    pad_token_id: int

    def __call__(self, items):
        feats = torch.tensor(np.stack([np.asarray(x["input_features"], dtype=np.float32) for x in items]))
        longest = max(len(x["labels"]) for x in items)
        labels = torch.full((len(items), longest), -100, dtype=torch.long)
        for i, x in enumerate(items):
            labels[i, :len(x["labels"])] = torch.tensor(x["labels"])
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": feats, "labels": labels}


def make_compute_metrics(tokenizer):
    def compute(pred):
        preds, labels = np.array(pred.predictions), np.array(pred.label_ids)
        preds[preds == -100] = tokenizer.pad_token_id
        labels[labels == -100] = tokenizer.pad_token_id
        return word_char_error(tokenizer.batch_decode(preds, skip_special_tokens=True),
                               tokenizer.batch_decode(labels, skip_special_tokens=True))
    return compute


def init_wandb(a):
    """Start the wandb run with our settings in its config (Trainer then logs into it). The w2v-BERT version reads
    --effective_batch, which this script does not have."""
    import wandb

    wandb.init(config={"git_commit": git_commit(), "effective_batch": a.batch * a.accum, "script_args": vars(a)})


def build_training_args(a, output_dir, cuda):
    from transformers import Seq2SeqTrainingArguments

    bf16 = cuda and torch.cuda.is_bf16_supported()
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir), per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        warmup_steps=a.warmup_ratio, lr_scheduler_type="linear",  # transformers 5: a value below 1 is a share of the steps
        bf16=bf16, fp16=cuda and not bf16,
        gradient_checkpointing=a.gradient_checkpointing, eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps",
        save_steps=a.eval_steps, save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="wer", greater_is_better=False,
        predict_with_generate=True, generation_max_length=a.eval_max_tokens, logging_steps=25, report_to=report_to(a),
        remove_unused_columns=False, dataloader_num_workers=a.workers, use_cpu=a.cpu, seed=a.seed, label_names=["labels"], **hub_args(a))


def main(a):
    from transformers import (AutoProcessor, EarlyStoppingCallback, Seq2SeqTrainer, WhisperForConditionalGeneration, set_seed)

    config.hf_login()
    setup_wandb(a)
    set_seed(a.seed)
    output_dir = config.RUNS_DIR / a.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if a.fetch_only:
        assert a.hub_model_id, "--fetch_only needs --hub_model_id"
        fetch_last_checkpoint(a.hub_model_id, output_dir)
        return

    speakers = train_data.split_speakers(a.language)  # speaker rule: no overlap, and `extra` is never loaded
    train_data.check_no_overlap(speakers["train"], {k: v for k, v in speakers.items() if k != "train"})
    print(f"Speaker check passed: {len(speakers['train'])} train speakers, none in dev, test or extra")

    lang = whisper_language(a.language)
    processor = AutoProcessor.from_pretrained(a.base)
    processor.tokenizer.set_prefix_tokens(language=lang, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(a.base)
    gc = model.generation_config
    gc.language, gc.task, gc.num_beams, gc.do_sample, gc.forced_decoder_ids = lang, "transcribe", 1, False, None
    model.config.forced_decoder_ids = None
    model.config.use_cache = not a.gradient_checkpointing

    train_ds = train_data.load_split("train", smoke=a.smoke, max_clips=a.max_train_clips, language=a.language)
    eval_ds = train_data.load_split("validation", smoke=a.smoke, max_clips=a.max_eval_clips, language=a.language)
    hours = sum(train_ds["audio_length"]) / 3600
    print(f"Base {a.base} | language {a.language} (token {lang}) | train {len(train_ds)} clips, {hours:.1f} h | "
          f"validation {len(eval_ds)} clips | run folder {output_dir}")

    cuda = torch.cuda.is_available() and not a.cpu
    trainer = Seq2SeqTrainer(
        model=model, args=build_training_args(a, output_dir, cuda), train_dataset=WhisperDataset(train_ds, processor),
        eval_dataset=WhisperDataset(eval_ds, processor),
        data_collator=WhisperCollator(model.config.decoder_start_token_id, processor.tokenizer.pad_token_id),
        compute_metrics=make_compute_metrics(processor.tokenizer), processing_class=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience), peak_memory_callback()])

    if a.wandb:
        init_wandb(a)
    baseline = trainer.evaluate()  # the start model on validation, so the fine-tuning gain can be read
    print(f"Validation before training: WER {baseline['eval_wer']:.4f}, CER {baseline['eval_cer']:.4f}")
    last = find_resume_checkpoint(output_dir)
    print(f"Resuming from {last}" if last else "Starting a new run")
    trainer.train(resume_from_checkpoint=last)

    best = output_dir / "best"
    trainer.save_model(str(best))  # the best checkpoint by validation WER (load_best_model_at_end)
    processor.save_pretrained(str(best))
    if a.hub_model_id:
        trainer.push_to_hub(commit_message="best model by validation WER")
    final = trainer.evaluate()
    (output_dir / "summary.json").write_text(json.dumps(
        {"args": vars(a), "git_commit": git_commit(), "train_hours": round(hours, 2), "validation_before": baseline,
         "validation_best": final, "log": trainer.state.log_history}, indent=1))
    print(f"\nValidation WER: before {baseline['eval_wer']:.4f}, best {final['eval_wer']:.4f} (CER {baseline['eval_cer']:.4f} -> "
          f"{final['eval_cer']:.4f}). Saved {best}")
    if a.wandb:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main(parse_args())
