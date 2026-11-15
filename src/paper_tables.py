# Tables and figure data for the paper draft (paper/), recomputed from the per-clip result files so no number is typed by hand.
#   1. Main Kinyarwanda results: pooled WER (all clips and picture prompts only), CER and per-utterance WER (CDLI-style) with 95%
#      speaker-bootstrap intervals and loop counts. Fine-tuned rows of the 10-epoch protocol are the mean of its 3 seeds: each bootstrap
#      resample draws the same clips for every seed and every system, so intervals and paired differences account for both.
#   2. Paired differences (A minus B) for every comparison the paper states, with intervals for WER, picture-only WER, CER, per-utterance WER.
#   3. Noise: pooled WER per condition for the clean-trained and the noise-trained model, and the change with its speaker-bootstrap interval.
# Writes results/analysis/paper_*.csv (aggregates only) and paper/generated/*.tex and *.dat (LaTeX table rows and pgfplots data).
# Needs the per-clip CSVs in results/zero_shot/ and results/noise_*/ (git-ignored; private Hub repo oluwagbotty/zero-shot-results).
# Usage: pixi run python src/paper_tables.py [--n_boot 2000]
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import compare_runs
import config
import scoring

OUT = config.ROOT / "paper" / "generated"
ANALYSIS = config.RESULTS_DIR / "analysis"
SEEDS = lambda run: [run, f"{run}-s2", f"{run}-s3"]  # the 10-epoch protocol was repeated with seeds 42, 2 and 3
# (label in the paper, per-clip file stems (several = mean over seeds), parameters, group). Every row is scored on the same 1,169 test clips.
MAIN_KY = [
    ("Whisper large-v3, CDLI fine-tuned", ["whisper-ky-cdli"], "1.55B", "baseline (CDLI)"),
    ("Whisper small, CDLI fine-tuned", ["whisper-small-cdli"], "0.24B", "baseline (CDLI)"),
    ("Whisper large-v3, typical Kinyarwanda", ["whisper-ky-leophill"], "1.55B", "zero-shot"),
    ("w2v-BERT 2.0 Kinyarwanda", ["w2vbert-ky"], "0.6B", "zero-shot"),
    ("w2v-BERT 2.0", SEEDS("w2vbert-ky-ft-10ep"), "0.6B", "fine-tuned, 10 epochs, mean of 3 seeds"),
    ("Conformer-CTC", SEEDS("nemo-ctc-ky-ft-10ep"), "0.12B", "fine-tuned, 10 epochs, mean of 3 seeds"),
    ("Conformer-CTC, noise-augmented", ["nemo-ctc-ky-ft-10ep-noise"], "0.12B", "fine-tuned, one run"),
    ("Conformer-Transducer (6 epochs)", ["nemo-rnnt-lr1e-4"], "0.12B", "fine-tuned, one run"),
    ("Conformer-CTC + Common Voice LM", ["nemo-ctc-ky-ft-10ep-lm-cv"], "0.12B", "seed-1 runs + 5-gram LM"),
    ("Conformer-CTC + mix LM", ["nemo-ctc-ky-ft-10ep-lm-mix"], "0.12B", "seed-1 runs + 5-gram LM"),
    ("w2v-BERT 2.0 + Common Voice LM", ["w2vbert-ky-ft-10ep-lm-cv"], "0.6B", "seed-1 runs + 5-gram LM"),
    ("w2v-BERT 2.0 + mix LM", ["w2vbert-ky-ft-10ep-lm-mix"], "0.6B", "seed-1 runs + 5-gram LM"),
]
# (label, system A stems, system B stems): change is A minus B, paired over the same clips and the same bootstrap resamples.
PAIRS_KY = [
    ("Conformer-CTC minus CDLI Whisper large", SEEDS("nemo-ctc-ky-ft-10ep"), ["whisper-ky-cdli"]),
    ("Conformer-CTC minus w2v-BERT", SEEDS("nemo-ctc-ky-ft-10ep"), SEEDS("w2vbert-ky-ft-10ep")),
    ("Conformer-CTC minus CDLI Whisper small", SEEDS("nemo-ctc-ky-ft-10ep"), ["whisper-small-cdli"]),
    ("w2v-BERT minus CDLI Whisper large", SEEDS("w2vbert-ky-ft-10ep"), ["whisper-ky-cdli"]),
    ("w2v-BERT fine-tuned minus zero-shot", SEEDS("w2vbert-ky-ft-10ep"), ["w2vbert-ky"]),
    ("typical-speech Whisper minus CDLI Whisper large", ["whisper-ky-leophill"], ["whisper-ky-cdli"]),
    ("noise-augmented minus clean-trained Conformer-CTC", ["nemo-ctc-ky-ft-10ep-noise"], ["nemo-ctc-ky-ft-10ep"]),
    ("Transducer minus CTC (both 6 epochs, lr 1e-4)", ["nemo-rnnt-lr1e-4"], ["nemo-ctc-lr1e-4"]),
    ("Conformer-CTC: mix LM minus greedy", ["nemo-ctc-ky-ft-10ep-lm-mix"], ["nemo-ctc-ky-ft-10ep"]),
    ("Conformer-CTC: mix LM minus Common Voice LM", ["nemo-ctc-ky-ft-10ep-lm-mix"], ["nemo-ctc-ky-ft-10ep-lm-cv"]),
    ("w2v-BERT: mix LM minus greedy", ["w2vbert-ky-ft-10ep-lm-mix"], ["w2vbert-ky-ft-10ep"]),
    ("w2v-BERT: mix LM minus Common Voice LM", ["w2vbert-ky-ft-10ep-lm-mix"], ["w2vbert-ky-ft-10ep-lm-cv"]),
    ("w2v-BERT + mix LM minus CDLI Whisper large", ["w2vbert-ky-ft-10ep-lm-mix"], ["whisper-ky-cdli"]),
    ("Conformer-CTC + mix LM minus CDLI Whisper large", ["nemo-ctc-ky-ft-10ep-lm-mix"], ["whisper-ky-cdli"]),
]

NOISE_PAIRS = {"ky": ("nemo-ctc-ky-ft-10ep", "nemo-ctc-ky-ft-10ep-noise"), "en": ("fastconformer-ctc-en-ft-10ep", "fastconformer-ctc-en-ft-10ep-noise")}
NOISES, SNRS = ["white", "babble", "cafeteria", "traffic"], [20, 10, 5, 0]

def loops(df):
    return int(df["loop_fixed"].astype(str).str.lower().isin(["true", "1"]).sum()) if "loop_fixed" in df else 0


def load_system(stems, folder=None):
    """Per-clip error counts of one system over its runs (one row per seed), CDLI-style normaliser, clips in audio_id order."""
    folder = folder or config.RESULTS_DIR / "zero_shot"
    frames = [scoring.prepare(pd.read_csv(Path(folder) / f"{s}.csv", keep_default_na=False)).sort_values("audio_id").reset_index(drop=True)
              for s in stems]
    ids = list(frames[0]["audio_id"])
    assert all(list(f["audio_id"]) == ids for f in frames), f"{stems}: the runs cover different clips"
    word = [compare_runs.clip_errors(f["ref_c"], f["pred_c"]) for f in frames]
    char = [compare_runs.clip_errors(f["ref_c"], f["pred_c"], "char") for f in frames]
    return {"ids": ids, "speakers": frames[0]["speaker_id"].to_numpy(), "picture": (frames[0]["prompt_type"] == "picture prompt").to_numpy(),
            "Ew": np.stack([e for e, _ in word]), "Lw": word[0][1], "Ec": np.stack([e for e, _ in char]), "Lc": char[0][1],
            "U": np.stack([f["utt_wer_c"].to_numpy() for f in frames]), "loops": loops(frames[0]), "n_runs": len(stems)}


def rates(system, idx):
    """Seed-mean pooled WER, picture-only pooled WER, CER and per-utterance WER (percent) on the clips idx."""
    pic = idx[system["picture"][idx]]
    pooled = lambda E, L, j: E[:, j].sum(axis=1).mean() / L[j].sum() * 100
    return {"WER": pooled(system["Ew"], system["Lw"], idx), "picture_WER": pooled(system["Ew"], system["Lw"], pic),
            "CER": pooled(system["Ec"], system["Lc"], idx), "utt_WER": system["U"][:, idx].mean() * 100}


def resamples(speakers, n_boot, seed=0):
    """Two-level bootstrap: speakers with replacement, then clips with replacement inside each drawn speaker."""
    rng = np.random.default_rng(seed)
    groups = {s: np.flatnonzero(speakers == s) for s in np.unique(speakers)}
    names = list(groups)
    return [np.concatenate([rng.choice(groups[s], size=len(groups[s]), replace=True) for s in rng.choice(names, size=len(names), replace=True)])
            for _ in range(n_boot)]


def interval(values):
    return round(float(np.percentile(values, 2.5)), 1), round(float(np.percentile(values, 97.5)), 1)


def main_table(n_boot):
    systems = {tuple(stems): load_system(stems) for _, stems, _, _ in MAIN_KY}
    ids = next(iter(systems.values()))["ids"]
    assert all(s["ids"] == ids for s in systems.values()), "every system must cover the same test clips"
    boot = resamples(next(iter(systems.values()))["speakers"], n_boot)
    full = np.arange(len(ids))
    rows = []
    for label, stems, params, group in MAIN_KY:
        sy = systems[tuple(stems)]
        point = rates(sy, full)
        draws = [rates(sy, idx) for idx in boot]
        row = {"label": label, "runs": "+".join(stems), "group": group, "params": params, "clips": len(ids), "loops": sy["loops"]}
        for k, v in point.items():
            row[k] = round(v, 1)
            row[f"{k}_low"], row[f"{k}_high"] = interval([d[k] for d in draws])
        per_seed = [sy["Ew"][i].sum() / sy["Lw"].sum() * 100 for i in range(sy["n_runs"])]
        row["seed_WER_min"], row["seed_WER_max"] = round(min(per_seed), 1), round(max(per_seed), 1)
        rows.append(row)
    return pd.DataFrame(rows), systems, boot


def pair_table(systems, boot, pairs):
    extra = {tuple(s) for _, a, b in pairs for s in (a, b)} - set(systems)
    systems = {**systems, **{k: load_system(list(k)) for k in extra}}
    full = np.arange(len(next(iter(systems.values()))["ids"]))
    rows = []
    for label, a, b in pairs:
        A, B = systems[tuple(a)], systems[tuple(b)]
        assert A["ids"] == B["ids"], label
        diff = lambda idx: {k: rates(A, idx)[k] - rates(B, idx)[k] for k in ("WER", "picture_WER", "CER", "utt_WER")}
        point, draws = diff(full), [diff(idx) for idx in boot]
        row = {"comparison": label, "A": "+".join(a), "B": "+".join(b)}
        for k, v in point.items():
            row[k] = round(v, 1)
            row[f"{k}_low"], row[f"{k}_high"] = interval([d[k] for d in draws])
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_ci(v, lo, hi, sign=False):
    f = (lambda x: f"{x:+.1f}") if sign else (lambda x: f"{x:.1f}")
    return f"{f(v)} {{\\scriptsize [{f(lo)}, {f(hi)}]}}"


def latex_main(table):
    lines, last = [], None
    for _, r in table.iterrows():
        if r["group"] != last:
            lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{r['group']}}}}} \\\\")
            last = r["group"]
        lines.append(f"\\quad {r['label']} & {r['params']} & {fmt_ci(r['WER'], r['WER_low'], r['WER_high'])} & {r['picture_WER']:.1f} & "
                     f"{r['CER']:.1f} & {r['utt_WER']:.1f} & {r['loops']} \\\\")
    return "\n".join(lines) + "\n"


def latex_pairs(pairs):
    return "\n".join(f"{r['comparison']} & {fmt_ci(r['WER'], r['WER_low'], r['WER_high'], True)} & "
                     f"{fmt_ci(r['picture_WER'], r['picture_WER_low'], r['picture_WER_high'], True)} & "
                     f"{fmt_ci(r['CER'], r['CER_low'], r['CER_high'], True)} & {fmt_ci(r['utt_WER'], r['utt_WER_low'], r['utt_WER_high'], True)} \\\\"
                     for _, r in pairs.iterrows()) + "\n"


# CPU table: (label, runtime and precision, benchmark model name, weights file size). Apple M1 Pro, the same 10 Kinyarwanda clips.
CPU_ROWS = [
    ("Whisper large-v3, CDLI", "PyTorch fp32", "whisper-ky-cdli", "6.2 GB"),
    ("Whisper large-v3, CDLI", "CTranslate2 int8", "whisper-ky-cdli-ct2-int8", "1.5 GB"),  # faster-whisper; timed with a scratch script, speed only
    ("Whisper small, CDLI", "PyTorch fp32", "whisper-small-cdli", "0.97 GB"),
    ("w2v-BERT 2.0", "PyTorch fp32", "w2vbert-ky", "2.3 GB"),
    ("w2v-BERT 2.0", "PyTorch int8", "w2vbert-ky-ft-3ep-int8", "0.8 GB"),
    ("Conformer-CTC, noise-augmented", "ONNX fp32", "nemo-ky-10ep-noise-onnx", "509 MB"),
    ("Conformer-CTC, noise-augmented", "ONNX int8", "nemo-ky-10ep-noise-int8", "196 MB"),
]


def cpu_table():
    """Each row from the unified benchmark of 15 Nov 2026 (cpu_benchmark_mac.csv, all models in one session) when it has the model,
    else from the earlier single-model runs (cpu_benchmark.csv); those rows get a dagger (separate run, same Mac and clips)."""
    unified = pd.read_csv(config.RESULTS_DIR / "cpu_benchmark_mac.csv")
    earlier = pd.read_csv(config.RESULTS_DIR / "cpu_benchmark.csv")
    rows = []
    for label, runtime, name, size in CPU_ROWS:
        sel = unified[unified["model"] == name]
        if sel.empty:
            sel = earlier[earlier["model"] == name]
            label = label + "$^\\dagger$"
        if sel.empty:
            continue
        two, ten = sel[sel["threads"] == 2].iloc[-1], sel[sel["threads"] == 10].iloc[-1]
        rows.append({"label": label, "runtime": runtime, "size": size, "s_2": two["median_s_per_clip"], "s_10": ten["median_s_per_clip"],
                     "max_2": two["max_s_per_clip"], "rtf_2": two["real_time_factor"], "ram_gb": max(two["peak_rss_gb"], ten["peak_rss_gb"])})
    return pd.DataFrame(rows)


def latex_cpu(table):
    fmt = lambda v: "--" if pd.isna(v) else f"{v:.2f}"
    return "\n".join(f"{r['label']} & {r['runtime']} & {r['size']} & {fmt(r['s_2'])} & {fmt(r['s_10'])} & {fmt(r['rtf_2'])} & {r['ram_gb']:.1f} \\\\"
                     for _, r in table.iterrows()) + "\n"


SEED_RUNS = [("w2v-BERT 2.0", SEEDS("w2vbert-ky-ft-10ep")), ("Conformer-CTC", SEEDS("nemo-ctc-ky-ft-10ep"))]


def seed_table():
    """Pooled WER, CER and per-utterance WER (CDLI-style) of each seed run of the 10-epoch protocol, on all test clips."""
    rows = []
    for label, stems in SEED_RUNS:
        for seed, stem in zip((42, 2, 3), stems):
            sy = load_system([stem])
            r = rates(sy, np.arange(len(sy["ids"])))
            rows.append({"model": label, "seed": seed, "run": stem, **{k: round(v, 1) for k, v in r.items()}})
    return pd.DataFrame(rows)


def latex_seeds(table):
    return "\n".join(f"{r['model']} & {r['seed']} & {r['WER']:.1f} & {r['picture_WER']:.1f} & {r['CER']:.1f} & {r['utt_WER']:.1f} \\\\"
                     for _, r in table.iterrows()) + "\n"


def latex_noise(noise):
    """Full noise table: one row per language and condition, clean-trained and noise-trained WER and the change with its interval."""
    name = {"ky": "Kinyarwanda", "en": "English"}
    out = []
    for _, r in noise.iterrows():
        cond = "clean" if r["noise"] == "clean" else f"{r['noise']} {int(r['snr'])}\\,dB"
        out.append(f"{name[r['language']]} & {cond} & {r['clean_trained_WER']:.1f} & {r['noise_trained_WER']:.1f} & "
                   f"{r['change']:+.1f} {{\\scriptsize [{r['low']:+.1f}, {r['high']:+.1f}]}} \\\\")
    return "\n".join(out) + "\n"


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
    table, systems, boot = main_table(a.n_boot)
    table.to_csv(ANALYSIS / "paper_main_ky.csv", index=False)
    (OUT / "table_main_rows.tex").write_text(latex_main(table))
    print(table[["label", "WER", "WER_low", "WER_high", "picture_WER", "CER", "utt_WER", "loops", "seed_WER_min", "seed_WER_max"]].to_string(index=False))
    pairs = pair_table(systems, boot, PAIRS_KY)
    pairs.to_csv(ANALYSIS / "paper_pairs_ky.csv", index=False)
    (OUT / "table_pairs_rows.tex").write_text(latex_pairs(pairs))
    print(pairs[["comparison", "WER", "WER_low", "WER_high", "picture_WER", "CER", "utt_WER"]].to_string(index=False))
    cpu = cpu_table()
    cpu.to_csv(ANALYSIS / "paper_cpu.csv", index=False)
    (OUT / "table_cpu_rows.tex").write_text(latex_cpu(cpu))
    print(cpu.to_string(index=False))
    noise = pd.concat([noise_rows(lang, a.n_boot) for lang in NOISE_PAIRS], ignore_index=True)
    noise.to_csv(ANALYSIS / "paper_noise.csv", index=False)
    pgf_data(noise)
    (OUT / "table_noise_rows.tex").write_text(latex_noise(noise))
    seeds = seed_table()
    seeds.to_csv(ANALYSIS / "paper_seeds_ky.csv", index=False)
    (OUT / "table_seed_rows.tex").write_text(latex_seeds(seeds))
    print(seeds.to_string(index=False))
    print(f"Wrote {ANALYSIS}/paper_main_ky.csv, paper_pairs_ky.csv, paper_noise.csv and the LaTeX inputs in {OUT}")


if __name__ == "__main__":
    main()
