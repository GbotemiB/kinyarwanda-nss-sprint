# Usability trade-off table (mentor feedback step 5): for each deployable model, accuracy next to what it costs on a device
# (size, CPU time at 2 / 4 / 10 threads, real-time factor, peak memory), from the unified CPU benchmark (scripts/cpu_benchmark_all.sh)
# and the full test-set summaries. Writes results/analysis/usability_tradeoffs.csv and .md.
# Accuracy of an int8 or ONNX app model is that of the model it was exported from, on the full test set (int8 differs by at most
# about half a WER point, CLAUDE.md section 15). Kinyarwanda WER and CER are both CDLI-style; English uses the plain normaliser.
# Usage: pixi run python src/usability_table.py [--bench results/cpu_benchmark_mac.csv] [--out results/analysis/usability_tradeoffs]
import argparse
from pathlib import Path

import pandas as pd

import config

# benchmark name -> (language, summary row with the full test-set accuracy, what it is)
ACCURACY = {
    "nemo-ky-10ep-noise-int8": ("ky", "nemo-ctc-ky-ft-10ep-noise", "Conformer-CTC, noise-trained, int8 (app)"),
    "nemo-ky-10ep-noise-onnx": ("ky", "nemo-ctc-ky-ft-10ep-noise", "Conformer-CTC, noise-trained, fp32 ONNX"),
    "nemo-ky-10ep-int8": ("ky", "nemo-ctc-ky-ft-10ep", "Conformer-CTC, clean-trained, int8"),
    "nemo-ky-10ep-onnx": ("ky", "nemo-ctc-ky-ft-10ep", "Conformer-CTC, clean-trained, fp32 ONNX"),
    "w2vbert-ky-ft-3ep-int8": ("ky", "w2vbert-ky-ft-3ep", "w2v-BERT 2.0 fine-tuned, int8 (PyTorch)"),
    "whisper-small-cdli": ("ky", "whisper-small-cdli", "CDLI Whisper small (loops fixed)"),
    "whisper-ky-cdli": ("ky", "whisper-ky-cdli", "CDLI Whisper large, baseline (loops fixed)"),
    "fastconformer-en-10ep-noise-int8": ("en", "fastconformer-ctc-en-ft-10ep-noise", "FastConformer-CTC, noise-trained, int8 (app)"),
    "fastconformer-en-10ep-noise-onnx": ("en", "fastconformer-ctc-en-ft-10ep-noise", "FastConformer-CTC, noise-trained, fp32 ONNX"),
    "fastconformer-en-10ep-int8": ("en", "fastconformer-ctc-en-ft-10ep", "FastConformer-CTC, clean-trained, int8"),
    "fastconformer-en-10ep-onnx": ("en", "fastconformer-ctc-en-ft-10ep", "FastConformer-CTC, clean-trained, fp32 ONNX"),
    "parakeet-ctc-en-onnx": ("en", "parakeet-ctc-en-ft", "Parakeet-CTC 0.6B fine-tuned, fp32 ONNX"),
    "whisper-small-ug-en-ft": ("en", "whisper-small-ug-en-ft", "Whisper small, Ugandan-start fine-tune"),
    "whisper-en-cdli": ("en", "whisper-en-cdli", "CDLI Whisper large, baseline"),
}
# Phrase mode (text-prompt test clips, query with repetitions removed): only measured for these Kinyarwanda models.
PHRASE_ROW = {"nemo-ky-10ep-int8": "nemo-ctc-ky-ft-10ep", "nemo-ky-10ep-onnx": "nemo-ctc-ky-ft-10ep",
              "nemo-ky-10ep-noise-int8": "nemo-ctc-ky-ft-10ep", "nemo-ky-10ep-noise-onnx": "nemo-ctc-ky-ft-10ep",
              "w2vbert-ky-ft-3ep-int8": "w2vbert-ky-ft-3ep"}
# The benchmark records file sizes for ONNX and saved int8 models only; PyTorch Whisper weights (fp32) are known sizes (CLAUDE.md section 15).
KNOWN_SIZE_MB = {"whisper-small-cdli": 967, "whisper-small-ug-en-ft": 967, "whisper-ky-cdli": 6170, "whisper-en-cdli": 6170}
SUMMARY = {"ky": config.RESULTS_DIR / "zero_shot_summary.csv", "en": config.RESULTS_DIR / "zero_shot_en_summary.csv"}
METRICS = {"ky": ("WER_cdli", "CER_cdli"), "en": ("WER", "CER")}  # Kinyarwanda: both CDLI-style


def accuracy(summaries, language, row):
    """Pooled WER, CER and loop count of the full test split for one summary row."""
    s = summaries[language]
    s = s[(s["model"] == row) & (s["split"] == "test")]
    if s.empty:
        return None
    best = s.sort_values("clips").iloc[-1]  # the full split, not a sample
    wer, cer = METRICS[language]
    return {"test_clips": int(best["clips"]), "WER": float(best[wer]), "CER": float(best[cer]), "loops": int(best["loops"])}


def phrase_top1(phrases, name):
    row = PHRASE_ROW.get(name)
    if row is None:
        return None
    p = phrases[(phrases["model"] == row) & (phrases["query"] == "repetitions removed first")]
    return None if p.empty else float(p.iloc[-1]["top1_acc"])


def size_mb(name, group):
    measured = pd.to_numeric(group["model_mb"], errors="coerce").max()
    return int(measured) if pd.notna(measured) else KNOWN_SIZE_MB.get(name)


def build(bench, summaries, phrases):
    rows = []
    for name, group in bench.groupby("model", sort=False):
        if name not in ACCURACY:
            continue
        language, acc_row, what = ACCURACY[name]
        acc = accuracy(summaries, language, acc_row) or {}
        by_threads = group.groupby("threads")
        row = {"language": language, "model": name, "what": what, "size_mb": size_mb(name, group),
               **{k: acc.get(k) for k in ("WER", "CER", "loops", "test_clips")}, "phrase_top1": phrase_top1(phrases, name),
               "peak_ram_gb": round(float(group["peak_rss_gb"].max()), 2), "cpu": group["cpu"].iloc[0],
               "max_cpu_busy_pct": float(pd.to_numeric(group["cpu_busy_pct"], errors="coerce").max())}
        for t in (2, 4, 10):
            sel = by_threads.get_group(t) if t in by_threads.groups else None
            row[f"s_per_clip_{t}t"] = None if sel is None else round(float(sel["median_s_per_clip"].iloc[-1]), 2)
            row[f"rtf_{t}t"] = None if sel is None else round(float(sel["real_time_factor"].iloc[-1]), 3)
        slow = by_threads.get_group(2) if 2 in by_threads.groups else group
        row["slowest_clip_2t_s"] = round(float(slow["max_s_per_clip"].iloc[-1]), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(x, digits=1):
    return "" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def markdown(table):
    lines = ["| Language | Model | Size (MB) | WER / CER | Phrase top-1 | s per clip, 2 / 4 / 10 threads | RTF, 2 threads | "
             "Slowest clip, 2 threads (s) | Peak RAM (GB) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.language} | {r.what} | {r.size_mb} | {fmt(r.WER)} / {fmt(r.CER)} | {fmt(r.phrase_top1)} | "
                     f"{fmt(r.s_per_clip_2t, 2)} / {fmt(r.s_per_clip_4t, 2)} / {fmt(r.s_per_clip_10t, 2)} | {fmt(r.rtf_2t, 3)} | "
                     f"{fmt(r.slowest_clip_2t_s, 1)} | {fmt(r.peak_ram_gb, 1)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(config.RESULTS_DIR / "cpu_benchmark_mac.csv"))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "analysis" / "usability_tradeoffs"), help="path without extension")
    a = ap.parse_args()
    bench = pd.read_csv(a.bench)
    summaries = {lang: pd.read_csv(path) for lang, path in SUMMARY.items()}
    table = build(bench, summaries, pd.read_csv(config.RESULTS_DIR / "phrase_match_summary.csv"))
    out = Path(a.out)
    table.to_csv(out.with_suffix(".csv"), index=False)
    Path(out.with_suffix(".md")).write_text(markdown(table))
    print(markdown(table))
    print(f"CPU: {', '.join(table['cpu'].unique())}; highest background CPU load during any row: {table['max_cpu_busy_pct'].max():.0f}%")
