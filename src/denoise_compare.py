# Audio cleaning, before and after: compare a model's noise evaluation with and without a denoiser (src/noise_eval.py --denoise),
# condition by condition, on the same clips. Pooled WER (CDLI-style normaliser for Kinyarwanda, plain for English) and CER (plain),
# and the change (denoised minus not) with a 95% speaker bootstrap interval (speakers resampled, then clips within each speaker).
# Reads the per-clip files in results/noise_<language>/ (git-ignored, they hold transcripts); writes an aggregate table without text.
# Usage: pixi run python src/denoise_compare.py --denoiser noisereduce [--language ky] [--models nemo-ky-10ep-noise-int8 nemo-ky-10ep-int8]
import argparse

import jiwer
import numpy as np
import pandas as pd

import config
import scoring


def clip_errors(df, language):
    """Per-clip word errors and reference words (CDLI-style for Kinyarwanda), and character errors and reference characters (plain)."""
    d = scoring.prepare(df)
    ref_w, pred_w = (d["ref_c"], d["pred_c"]) if language == "ky" else (d["ref_n"], d["pred_n"])
    out = pd.DataFrame({"audio_id": d["audio_id"].values, "speaker_id": d["speaker_id"].values,
                        "condition": (d["noise"].astype(str) + " " + d["snr"].astype(str)).str.strip().values})
    words = [jiwer.process_words(r, p) if r else None for r, p in zip(ref_w, pred_w)]
    out["we"] = [w.substitutions + w.deletions + w.insertions if w else 0 for w in words]
    out["wl"] = [len(r.split()) for r in ref_w]
    chars = [jiwer.process_characters(r, p) for r, p in zip(d["ref_n"], d["pred_n"])]
    out["ce"] = [c.substitutions + c.deletions + c.insertions for c in chars]
    out["cl"] = [len(r) for r in d["ref_n"]]
    return out


def speaker_bootstrap(speakers, base_err, new_err, ref_len, n=2000, seed=0):
    """95% interval of the pooled-rate change (new minus base, in percent) with speakers resampled, then clips within each speaker."""
    rng = np.random.default_rng(seed)
    speakers = np.asarray(speakers)
    groups = {s: np.where(speakers == s)[0] for s in np.unique(speakers)}
    names = np.array(list(groups))
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(groups[s], len(groups[s])) for s in rng.choice(names, len(names))])
        diffs.append(100 * (new_err[idx].sum() - base_err[idx].sum()) / ref_len[idx].sum())
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def compare(base, new, language):
    """One row per condition: WER and CER without and with the denoiser, and the WER change with its interval. Clips are paired by id."""
    a, b = clip_errors(base, language), clip_errors(new, language)
    rows = []
    for cond, ga in a.groupby("condition", sort=False):
        gb = b[b["condition"] == cond].set_index("audio_id").reindex(ga["audio_id"])
        assert gb["we"].notna().all(), f"{cond}: the denoised run is missing clips"
        ga = ga.reset_index(drop=True)
        lo, hi = speaker_bootstrap(ga["speaker_id"].values, ga["we"].values, gb["we"].values, ga["wl"].values)
        w0, w1 = 100 * ga["we"].sum() / ga["wl"].sum(), 100 * gb["we"].sum() / ga["wl"].sum()
        rows.append({"condition": cond, "clips": len(ga), "WER": round(w0, 1), "WER_denoised": round(w1, 1), "WER_change": round(w1 - w0, 1),
                     "WER_change_low": round(lo, 1), "WER_change_high": round(hi, 1),
                     "CER": round(100 * ga["ce"].sum() / ga["cl"].sum(), 1), "CER_denoised": round(100 * gb["ce"].sum() / ga["cl"].sum(), 1)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denoiser", required=True, help="the --denoise value used in src/noise_eval.py (noisereduce, deepfilter)")
    ap.add_argument("--language", choices=["ky", "en"], default="ky")
    ap.add_argument("--models", nargs="+", default=["nemo-ky-10ep-noise-int8", "nemo-ky-10ep-int8"])
    a = ap.parse_args()
    folder = config.RESULTS_DIR / f"noise_{a.language}"
    tables = []
    for m in a.models:
        base = pd.read_csv(folder / f"{m}.csv", keep_default_na=False)
        new = pd.read_csv(folder / f"{m}+{a.denoiser}.csv", keep_default_na=False)
        tables.append(compare(base, new, a.language).assign(model=m, denoiser=a.denoiser))
    table = pd.concat(tables, ignore_index=True)
    table = table[["model", "denoiser"] + [c for c in table.columns if c not in ("model", "denoiser")]]
    out = config.RESULTS_DIR / "analysis" / f"denoise_{a.denoiser}_{a.language}.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
