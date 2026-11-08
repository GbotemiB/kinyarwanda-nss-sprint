# Tables and figure data for the paper draft (paper/), recomputed from the per-clip result files so no number is typed by hand.
#   1. Main Kinyarwanda results: pooled WER, CER and per-utterance WER (CDLI-style) with 95% speaker-bootstrap intervals, loops, size and
#      CPU time (from results/cpu_benchmark.csv, 2 threads; models of the same architecture share a timing).
#   2. Noise: pooled WER per condition for the clean-trained and the noise-trained model, and the change with its speaker-bootstrap interval.
# Writes results/analysis/paper_*.csv (aggregates only) and paper/generated/*.tex and *.dat (LaTeX table rows and pgfplots data).
# Needs the per-clip CSVs in results/zero_shot/ and results/noise_*/ (git-ignored; private Hub repo oluwagbotty/zero-shot-results).
# Usage: pixi run python src/paper_tables.py [--n_boot 2000]
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import compare_runs
import config
import error_analysis
import scoring

OUT = config.ROOT / "paper" / "generated"
ANALYSIS = config.RESULTS_DIR / "analysis"
# (label in the paper, per-clip file stem, parameters, CPU benchmark row whose 2-thread time applies, group)
MAIN_KY = [
    ("Whisper large-v3, CDLI fine-tuned", "whisper-ky-cdli", "1.55B", "whisper-ky-cdli", "baseline"),
    ("Whisper small, CDLI fine-tuned", "whisper-small-cdli", "0.24B", "whisper-small-cdli", "baseline"),
    ("Whisper large-v3, typical Kinyarwanda", "whisper-ky-leophill", "1.55B", None, "zero-shot"),  # CPU time not measured
    ("w2v-BERT 2.0 Kinyarwanda", "w2vbert-ky", "0.6B", "w2vbert-ky", "zero-shot"),
    ("w2v-BERT 2.0", "w2vbert-ky-ft-3ep", "0.6B", "w2vbert-ky", "fine-tuned"),
    ("Conformer-Transducer (RNN-T)", "nemo-rnnt-lr1e-4", "0.12B", None, "fine-tuned"),
    ("Conformer-CTC", "nemo-ctc-ky-ft-10ep", "0.12B", "nemo-ctc-onnx", "fine-tuned"),
    ("Conformer-CTC, noise-augmented", "nemo-ctc-ky-ft-10ep-noise", "0.12B", "nemo-ctc-onnx", "fine-tuned"),
    ("Conformer-CTC + 5-gram LM", "nemo-ctc-ky-ft-10ep-lm-mix", "0.12B", "nemo-ctc-onnx", "fine-tuned + LM"),
    ("w2v-BERT 2.0 + 5-gram LM", "w2vbert-ky-ft-3ep-lm-mix", "0.6B", "w2vbert-ky", "fine-tuned + LM"),
]
NOISE_PAIRS = {"ky": ("nemo-ctc-ky-ft-10ep", "nemo-ctc-ky-ft-10ep-noise"), "en": ("fastconformer-ctc-en-ft-10ep", "fastconformer-ctc-en-ft-10ep-noise")}
NOISES, SNRS = ["white", "babble", "cafeteria", "traffic"], [20, 10, 5, 0]


def loops(df):
    return int(df["loop_fixed"].astype(str).str.lower().isin(["true", "1"]).sum()) if "loop_fixed" in df else 0


def cpu_seconds(name, threads=2):
    if name is None:
        return None
    b = pd.read_csv(config.RESULTS_DIR / "cpu_benchmark.csv")
    row = b[(b["model"] == name) & (b["threads"] == threads)]
    return float(row["median_s_per_clip"].iloc[-1]) if len(row) else None


def main_table(n_boot):
    rows = []
    for label, stem, params, cpu_name, group in MAIN_KY:
        df = scoring.prepare(pd.read_csv(config.RESULTS_DIR / "zero_shot" / f"{stem}.csv", keep_default_na=False))
        h = error_analysis.headline(df, n_boot)
        rows.append({"label": label, "file": stem, "group": group, "params": params, "clips": len(df), **h, "loops": loops(df),
                     "cpu_s_2_threads": cpu_seconds(cpu_name)})
    return pd.DataFrame(rows)


def latex_main(table):
    lines, last = [], None
    for _, r in table.iterrows():
        if r["group"] != last:
            lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{r['group']}}}}} \\\\")
            last = r["group"]
        cpu = "--" if pd.isna(r["cpu_s_2_threads"]) else f"{r['cpu_s_2_threads']:.1f}"
        lines.append(f"\\quad {r['label']} & {r['params']} & {r['WER']:.1f} {{\\scriptsize [{r['WER_low']:.1f}, {r['WER_high']:.1f}]}} & "
                     f"{r['CER']:.1f} & {r['utt_WER']:.1f} & {cpu} \\\\")
    return "\n".join(lines) + "\n"


def noise_rows(language, n_boot):
    base_name, tuned_name = NOISE_PAIRS[language]
    ref_col, pred_col = ("ref_c", "pred_c") if language == "ky" else ("ref_n", "pred_n")
    read = lambda n: scoring.prepare(pd.read_csv(config.RESULTS_DIR / f"noise_{language}" / f"{n}.csv", keep_default_na=False))
    base, tuned = read(base_name), read(tuned_name)
    rows = []
    for noise, snr in [("clean", None)] + [(n, s) for n in NOISES for s in SNRS]:
        pick = lambda df: (df[df["noise"] == noise] if snr is None else df[(df["noise"] == noise) & (df["snr"].astype(str).isin([str(snr), f"{snr}.0"]))]
                           ).sort_values("audio_id").reset_index(drop=True)
        b, t = pick(base), pick(tuned)
        assert len(b) == len(t) == 200 and list(b["audio_id"]) == list(t["audio_id"]), (language, noise, snr)
        be, bl = compare_runs.clip_errors(b[ref_col], b[pred_col])
        te, tl = compare_runs.clip_errors(t[ref_col], t[pred_col])
        change = compare_runs.bootstrap_change(b["speaker_id"].to_numpy(), be, bl, te, tl, n_boot)
        rows.append({"language": language, "noise": noise, "snr": snr, "clean_trained_WER": round(be.sum() / bl.sum() * 100, 1),
                     "noise_trained_WER": round(te.sum() / tl.sum() * 100, 1), "change": change["change"], "low": change["low"],
                     "high": change["high"]})
    return pd.DataFrame(rows)


def pgf_data(noise):
    """One .dat file per language and noise type: snr, clean-trained WER, noise-trained WER (clean speech at x = 30)."""
    for (language, kind), g in noise[noise["noise"] != "clean"].groupby(["language", "noise"]):
        clean = noise[(noise["language"] == language) & (noise["noise"] == "clean")].iloc[0]
        rows = [(30, clean["clean_trained_WER"], clean["noise_trained_WER"])] + list(zip(g["snr"], g["clean_trained_WER"], g["noise_trained_WER"]))
        text = "snr base aug\n" + "\n".join(f"{int(s)} {a} {b}" for s, a, b in sorted(rows)) + "\n"
        (OUT / f"noise_{language}_{kind}.dat").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    table = main_table(a.n_boot)
    table.to_csv(ANALYSIS / "paper_main_ky.csv", index=False)
    (OUT / "table_main_rows.tex").write_text(latex_main(table))
    print(table[["label", "params", "WER", "WER_low", "WER_high", "CER", "utt_WER", "loops", "cpu_s_2_threads"]].to_string(index=False))
    noise = pd.concat([noise_rows(lang, a.n_boot) for lang in NOISE_PAIRS], ignore_index=True)
    noise.to_csv(ANALYSIS / "paper_noise.csv", index=False)
    pgf_data(noise)
    print(noise.to_string(index=False))
    print(f"Wrote {ANALYSIS / 'paper_main_ky.csv'}, {ANALYSIS / 'paper_noise.csv'} and the LaTeX inputs in {OUT}")


if __name__ == "__main__":
    main()
