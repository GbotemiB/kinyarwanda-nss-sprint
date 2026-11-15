# Paper tables for several systems on the same clips (CDLI-style normaliser throughout):
#   1. Pooled WER, CER and per-utterance WER, each with a 95% interval from a speaker bootstrap (speakers resampled, then clips).
#   2. Error types per severity group and per prompt type, in WER points (share of reference words): substitutions split by how close
#      the wrong word is to the right one (near: character similarity 0.75 or more, mid: 0.5 to 0.75, far: below 0.5), deletions and
#      insertions. Near misses are words one or two letters off; far ones are different words.
# The word alignment does not look at letters, so on a tie (one substitution plus one insertion either way) a near miss can be
# counted as a far substitution. This makes the near-miss share a slight underestimate.
# Severity groups have only 3 test speakers each: describe them, do not rank them.
# Usage: pixi run python src/error_analysis.py --csvs results/zero_shot/w2vbert-ky-ft-3ep.csv results/zero_shot/nemo-ctc-lr1e-4.csv
import argparse
import collections
from pathlib import Path

import numpy as np
import pandas as pd

import compare_runs
import config
import data
import results_store
import rover
import scoring
import variant_wer

OUT_DIR = config.RESULTS_DIR / "analysis"
TYPES = ["sub_near", "sub_mid", "sub_far", "deletion", "insertion"]


def error_types(refs, hyps):
    """Word errors by type, in percent of the reference words, and the total (the WER)."""
    counts, n_words = collections.Counter(), 0
    for ref, hyp in zip(refs, hyps):
        n_words += len(ref.split())
        for a, b in rover.align(ref.split(), hyp.split()):
            if a and b and a != b:
                sim = variant_wer.similarity(a, b)
                counts["sub_near" if sim >= 0.75 else "sub_mid" if sim >= 0.5 else "sub_far"] += 1
            elif a and not b:
                counts["deletion"] += 1
            elif b and not a:
                counts["insertion"] += 1
    out = {t: round(100 * counts[t] / n_words, 1) for t in TYPES}
    out["total"] = round(100 * sum(counts.values()) / n_words, 1)
    return out


def absolute_interval(speakers, errors, lengths, n_boot=2000, seed=0):
    """Pooled rate (percent) with a 95% interval: speakers resampled with replacement, then clips inside each drawn speaker."""
    rng = np.random.default_rng(seed)
    speakers = np.asarray(speakers)
    groups = {s: np.flatnonzero(speakers == s) for s in np.unique(speakers)}
    names = list(groups)
    values = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(groups[s], size=len(groups[s]), replace=True)
                              for s in rng.choice(names, size=len(names), replace=True)])
        values[i] = errors[idx].sum() / lengths[idx].sum() * 100
    return {"value": round(errors.sum() / lengths.sum() * 100, 1), "low": round(np.percentile(values, 2.5), 1),
            "high": round(np.percentile(values, 97.5), 1)}


def headline(df, n_boot=2000):
    """WER, CER and per-utterance WER (CDLI-style) with speaker-bootstrap intervals, for one prepared frame."""
    row = {}
    for key, level in (("WER", "word"), ("CER", "char")):
        err, length = compare_runs.clip_errors(df["ref_c"], df["pred_c"], level)
        row[key] = absolute_interval(df["speaker_id"], err, length, n_boot)
    row["utt_WER"] = absolute_interval(df["speaker_id"], df["utt_wer_c"].to_numpy(), np.ones(len(df)), n_boot)
    return {f"{k}{'' if part == 'value' else '_' + part}": v[part] for k, v in row.items() for part in ("value", "low", "high")}


def by_group(df, column):
    """Error types for each value of `column` (for example severity or prompt_type)."""
    return pd.DataFrame({g: error_types(list(d["ref_c"]), list(d["pred_c"])) for g, d in df.groupby(column)}).T


def main(a):
    speakers = data.load_speaker_metadata("ky")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, groups = [], []
    for path in a.csvs:
        name = Path(path).stem
        df = scoring.prepare(pd.read_csv(results_store.local_csv(path), keep_default_na=False)).merge(speakers, on="speaker_id", how="left")
        rows.append({"system": name, "clips": len(df), **headline(df, a.n_boot)})
        for column in ("severity", "prompt_type"):
            g = by_group(df, column)
            g.insert(0, "system", name)
            g.insert(1, "group_by", column)
            groups.append(g)
        print(f"\n== {name}: error types in WER points (CDLI-style)")
        print(pd.concat([pd.DataFrame({"all": error_types(list(df["ref_c"]), list(df["pred_c"]))}).T,
                         by_group(df, "severity"), by_group(df, "prompt_type")]).to_string())
    table = pd.DataFrame(rows)
    print("\nHeadline numbers with 95% speaker-bootstrap intervals (CDLI-style normaliser):\n" + table.to_string(index=False))
    table.to_csv(OUT_DIR / f"{a.label}_headline.csv", index=False)
    pd.concat(groups).rename_axis("group").reset_index().to_csv(OUT_DIR / f"{a.label}_error_types.csv", index=False)
    print(f"\nSaved {OUT_DIR / (a.label + '_headline.csv')} and {OUT_DIR / (a.label + '_error_types.csv')}. "
          "Severity groups have 3 test speakers each: describe them, do not rank them.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="per-clip result CSVs (same clips)")
    ap.add_argument("--label", default="test", help="prefix of the output files")
    ap.add_argument("--n_boot", type=int, default=2000)
    main(ap.parse_args())
