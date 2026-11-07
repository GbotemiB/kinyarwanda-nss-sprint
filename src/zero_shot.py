# Zero-shot test of one registry model on the test split, with CDLI-style scoring.
# Resumable: every clip is written to the CSV as soon as it is done, and clips already in the CSV
# are skipped on restart. Default is 50 clips spread over the test speakers (use --all for the full set).
# Usage: pixi run python src/zero_shot.py <model name> [--n 50 | --all] [--split test|validation] [--threads 4] [--device cuda]
#        [--fp32]  (Whisper only: fp32 instead of fp16 on cuda. Results are saved as <model name>-fp32)
#        [--weights PATH --label NAME]  (score other weights of the same model family, results saved under NAME)
import argparse
import time

import pandas as pd

import config
import data
import models
import scoring
from smoke_models import peak_rss_gb

LANGUAGE = "ky"
OUT_DIR = config.RESULTS_DIR / "zero_shot"
SUMMARY_CSV = config.RESULTS_DIR / "zero_shot_summary.csv"


def output_paths(language):
    """Folder for the per-clip CSVs and the summary table of one language. Kinyarwanda keeps the original names; English results go to
    results/zero_shot_en/ and results/zero_shot_en_summary.csv, so the two languages never mix."""
    if language == "ky":
        return OUT_DIR, SUMMARY_CSV
    return config.RESULTS_DIR / f"zero_shot_{language}", config.RESULTS_DIR / f"zero_shot_{language}_summary.csv"

ROW_COLUMNS = ["audio_id", "speaker_id", "prompt_type", "audio_length", "reference",
               "prediction", "prediction_raw", "loop_fixed", "seconds"]


def read_done(path):
    """Clip rows already saved in a results CSV (empty frame if there is none yet)."""
    if path.exists():
        return pd.read_csv(path, keep_default_na=False)
    return pd.DataFrame(columns=ROW_COLUMNS)


def append_row(path, row):
    pd.DataFrame([row], columns=ROW_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def make_row(meta, prediction, raw, fixed, seconds):
    return {"audio_id": meta["audio_id"], "speaker_id": meta["speaker_id"], "prompt_type": meta["prompt_type"],
            "audio_length": meta["audio_length"], "reference": meta["transcription"],
            "prediction": prediction, "prediction_raw": raw, "loop_fixed": fixed, "seconds": round(seconds, 3)}


def update_summary(path, row):
    """Keep one summary row per (model, split, n clips). A rerun replaces its old row.
    Old rows without a split column are test rows."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old_split = old["split"].fillna("test") if "split" in old else pd.Series("test", index=old.index)
        row_split = row["split"] if "split" in row else "test"
        same = (old["model"] == row["model"]) & (old["clips"] == row["clips"]) & (old_split == row_split)
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)


def make_summary(name, df, kinds, device, peak, split="test"):
    """One summary row for a scored frame. `kinds` is scoring.by_prompt_type(df)."""
    return {"model": name, "split": split, "clips": len(df), "speakers": df["speaker_id"].nunique(), **scoring.score(df),
            "text_prompt_WER": kinds["WER"]["text prompt"] if "text prompt" in kinds.index else None,
            "picture_prompt_WER": kinds["WER"]["picture prompt"] if "picture prompt" in kinds.index else None,
            "text_prompt_CER": kinds["CER"]["text prompt"] if "text prompt" in kinds.index else None,
            "picture_prompt_CER": kinds["CER"]["picture prompt"] if "picture prompt" in kinds.index else None,
            "device": device, "peak_memory_gb": peak}


def peak_memory(device):
    if device == "cuda":
        import torch

        return torch.cuda.max_memory_allocated() / 1e9
    return peak_rss_gb()


def result_label(name, fp32):
    """Name used for the results CSV and the summary row. An fp32 run must not mix with the default run."""
    return f"{name}-fp32" if fp32 else name


def run(name, n, threads, device, split="test", fp32=False, label=None, repo=None, language=LANGUAGE):
    label = label or result_label(name, fp32)
    out_dir, summary_csv = output_paths(language)
    out = out_dir / f"{label}.csv" if split == "test" else out_dir / split / f"{label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    config.hf_login()

    selected = data.select_clips(language, n, split)
    done = set(read_done(out)["audio_id"])
    todo = [r for r in selected if r["audio_id"] not in done]
    print(f"{name} ({split}): {len(selected)} clips selected, {len(done & {r['audio_id'] for r in selected})} already done, "
          f"{len(todo)} to run")

    if todo:
        t0 = time.time()
        model = models.load_model(name, num_threads=threads, device=device, fp32=fp32, repo=repo)
        used_device = getattr(model, "device", "cpu")
        print(f"loaded in {time.time() - t0:.1f} s on {used_device}")
        model.transcribe([[0.0] * 16000])  # warm-up, so the first clip's time is fair
        for k, (meta, audio) in enumerate(data.iter_audio(language, todo, split), 1):
            t0 = time.time()
            pred = model.transcribe([audio])[0]
            secs = time.time() - t0
            raw = getattr(model, "last_raw", [pred])[0]
            fixed = bool(getattr(model, "last_fixed", [False])[0])
            append_row(out, make_row(meta, pred, raw, fixed, secs))
            print(f"  {k}/{len(todo)} done", end="\r")
        print()
        peak = round(peak_memory(used_device), 2)
    else:
        used_device, peak = "n/a", None

    df = scoring.prepare(read_done(out))
    df = df[df["audio_id"].isin({r["audio_id"] for r in selected})]  # score only the selected clips
    df = df.merge(data.load_speaker_metadata(language), on="speaker_id", how="left")
    kinds = scoring.by_prompt_type(df)
    summary = make_summary(label, df, kinds, used_device, peak, split)
    print("\n" + "\n".join(f"  {k}: {v}" for k, v in summary.items()))
    print("\nWER and CER by prompt type (text = read sentences, picture = free descriptions):")
    print(kinds.to_string())
    print("\nUtterance WER and CER by severity, speaker-averaged (few speakers per group, do not over-read):")
    print(pd.DataFrame({"utt_WER": scoring.by_severity(df), "utt_CER": scoring.by_severity(df, "utt_cer")}).to_string())
    update_summary(summary_csv, summary)
    print(f"\nClips: {out}\nSummary: {summary_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(models.MODELS))
    ap.add_argument("--n", type=int, default=50, help="clips, spread over the test speakers")
    ap.add_argument("--all", action="store_true", help="the whole split (test 1,169 clips, validation 518)")
    ap.add_argument("--split", choices=["test", "validation"], default="test")
    ap.add_argument("--language", choices=["ky", "en"], default="ky", help="ky: Kinyarwanda dataset; en: Rwandan English dataset")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: automatic)")
    ap.add_argument("--fp32", action="store_true", help="Whisper only: fp32 instead of fp16 on cuda")
    ap.add_argument("--weights", default=None, help="use these weights (a local path or Hugging Face name) instead of the registry entry's")
    ap.add_argument("--label", default=None, help="name for the results CSV and the summary row (needed with --weights, so runs do not mix)")
    a = ap.parse_args()
    if a.fp32 and models.MODELS[a.model]["family"] != "hf_whisper":
        ap.error("--fp32 is only for Whisper models")
    if a.weights and not a.label:
        ap.error("--weights needs --label, so its results do not mix with the registry model's")
    run(a.model, None if a.all else a.n, a.threads, a.device, a.split, a.fp32, a.label, a.weights, a.language)
