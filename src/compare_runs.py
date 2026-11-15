# Compare two runs on the same clips: for example zero-shot w2vbert-ky against the fine-tuned model.
# Reads two per-clip result CSVs (columns audio_id, speaker_id, prompt_type, reference, prediction, ...),
# keeps the clips both have, and prints overall, by prompt type, by severity and per speaker results, and a
# bootstrap interval for the change in WER and CER. With only 9 test speakers the interval resamples speakers
# first, then clips, so it does not claim more certainty than the data gives.
# Usage: pixi run python src/compare_runs.py --baseline results/zero_shot/w2vbert-ky.csv \
#            --tuned results/finetune/w2vbert-ky-ft_test.csv [--label w2vbert-ky-ft] [--run_summary summary.json]
import argparse
import json

import jiwer
import numpy as np
import pandas as pd

import config
import data
import results_store
import scoring


def load_pair(base_path, tuned_path):
    """Read both CSVs and keep the clips in both, in the same order. Returns (baseline, tuned)."""
    base = pd.read_csv(results_store.local_csv(base_path), keep_default_na=False)
    tuned = pd.read_csv(results_store.local_csv(tuned_path), keep_default_na=False)
    shared = sorted(set(base["audio_id"]) & set(tuned["audio_id"]))
    assert shared, "the two result files have no clips in common"
    pick = lambda df: df[df["audio_id"].isin(shared)].sort_values("audio_id").reset_index(drop=True)
    base, tuned = pick(base), pick(tuned)
    assert list(base["reference"]) == list(tuned["reference"]), "same clip IDs but different references"
    return base, tuned


def clip_errors(refs, hyps, level="word"):
    """Per-clip error counts and reference lengths, so a pooled rate can be recomputed on any resample."""
    process = jiwer.process_words if level == "word" else jiwer.process_characters
    errors, lengths = [], []
    for r, h in zip(refs, hyps):
        o = process(r, h)
        errors.append(o.substitutions + o.deletions + o.insertions)
        lengths.append(o.substitutions + o.deletions + o.hits)
    return np.array(errors), np.array(lengths)


def bootstrap_change(speakers, base_err, base_len, tuned_err, tuned_len, n_boot=2000, seed=0):
    """Change in pooled error rate (tuned minus baseline, in points) with a 95% interval. Each resample draws
    speakers with replacement, then clips with replacement inside each drawn speaker."""
    rng = np.random.default_rng(seed)
    speakers = np.asarray(speakers)
    groups = {s: np.flatnonzero(speakers == s) for s in np.unique(speakers)}
    names = list(groups)
    point = (tuned_err.sum() / tuned_len.sum() - base_err.sum() / base_len.sum()) * 100
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(groups[s], size=len(groups[s]), replace=True)
                              for s in rng.choice(names, size=len(names), replace=True)])
        deltas[b] = (tuned_err[idx].sum() / tuned_len[idx].sum() - base_err[idx].sum() / base_len[idx].sum()) * 100
    return {"change": round(point, 1), "low": round(np.percentile(deltas, 2.5), 1),
            "high": round(np.percentile(deltas, 97.5), 1), "share_better": round((deltas < 0).mean() * 100, 1)}


def error_breakdown(refs, hyps):
    """How the errors split, as percent of the reference length: substitutions, deletions and insertions, for words and for characters.
    Also the predicted words per reference word (below 1 means the model writes less than was said) and the number of empty predictions."""
    refs, hyps = list(refs), list(hyps)
    words, chars = jiwer.process_words(refs, hyps), jiwer.process_characters(refs, hyps)
    n_words, n_chars = sum(len(r.split()) for r in refs), sum(len(r) for r in refs)
    pct = lambda count, total: round(100 * count / total, 1)
    return {"word_sub": pct(words.substitutions, n_words), "word_del": pct(words.deletions, n_words), "word_ins": pct(words.insertions, n_words),
            "char_sub": pct(chars.substitutions, n_chars), "char_del": pct(chars.deletions, n_chars), "char_ins": pct(chars.insertions, n_chars),
            "pred_per_ref_words": round(sum(len(h.split()) for h in hyps) / n_words, 3), "empty_predictions": sum(h.strip() == "" for h in hyps)}


def deletions_by_length(df, ref_col, pred_col, edges=(0, 8, 15, 22, 31)):
    """Word deletions (percent of reference words) per clip length bucket in seconds. Needs the column audio_length."""
    buckets = pd.cut(df["audio_length"], list(edges))
    rows = {}
    for bucket, g in df.groupby(buckets, observed=True):
        n_words = sum(len(r.split()) for r in g[ref_col])
        rows[str(bucket)] = {"clips": len(g), "word_del": round(100 * jiwer.process_words(list(g[ref_col]), list(g[pred_col])).deletions / n_words, 1)}
    return pd.DataFrame(rows).T


def per_speaker(base, tuned):
    """WER per speaker before and after (percent), and the change. Frames must be prepared and aligned."""
    rows = []
    for spk in sorted(base["speaker_id"].unique()):
        b, t = base[base["speaker_id"] == spk], tuned[tuned["speaker_id"] == spk]
        refs = list(b["ref_n"])
        wb, wt = jiwer.wer(refs, list(b["pred_n"])) * 100, jiwer.wer(refs, list(t["pred_n"])) * 100
        cb, ct = jiwer.wer(list(b["ref_c"]), list(b["pred_c"])) * 100, jiwer.wer(list(t["ref_c"]), list(t["pred_c"])) * 100
        rows.append({"speaker": spk, "severity": b["severity"].iloc[0] if "severity" in b else "", "clips": len(b),
                     "WER_before": round(wb, 1), "WER_after": round(wt, 1), "change": round(wt - wb, 1),
                     "WER_cdli_before": round(cb, 1), "WER_cdli_after": round(ct, 1), "change_cdli": round(ct - cb, 1)})
    return pd.DataFrame(rows)


def compare(base, tuned, n_boot=2000):
    """All comparison tables for two aligned result frames."""
    sev = data.load_speaker_metadata("ky")
    prep = lambda df: scoring.prepare(df).merge(sev, on="speaker_id", how="left").sort_values("audio_id").reset_index(drop=True)
    b, t = prep(base), prep(tuned)
    assert list(b["audio_id"]) == list(t["audio_id"])
    overall = pd.DataFrame({"before": scoring.score(b), "after": scoring.score(t)})
    overall["change"] = (overall["after"] - overall["before"]).round(1)
    kinds = pd.concat({"before": scoring.by_prompt_type(b), "after": scoring.by_prompt_type(t)}, axis=1)
    severity = pd.DataFrame({"before": scoring.by_severity(b), "after": scoring.by_severity(t)})
    severity["change"] = (severity["after"] - severity["before"]).round(1)
    boot = {}
    for level, ref_col in [("word", "ref_n"), ("char", "ref_n")]:
        be, bl = clip_errors(b[ref_col], b["pred_n"], level)
        te, tl = clip_errors(t[ref_col], t["pred_n"], level)
        boot["WER" if level == "word" else "CER"] = bootstrap_change(b["speaker_id"], be, bl, te, tl, n_boot)
    # The same change under the CDLI-style normaliser (the numbers we compare with CDLI), and where the errors come from.
    # Pooled WER and CER are error sums over reference lengths. The per-utterance WER is a mean, so its "lengths" are ones.
    boot_cdli = {}
    for key, level in (("WER", "word"), ("CER", "char")):
        be, bl = clip_errors(b["ref_c"], b["pred_c"], level)
        te, tl = clip_errors(t["ref_c"], t["pred_c"], level)
        boot_cdli[key] = bootstrap_change(b["speaker_id"], be, bl, te, tl, n_boot)
    ones = np.ones(len(b))
    boot_cdli["utt_WER"] = bootstrap_change(b["speaker_id"], b["utt_wer_c"].to_numpy(), ones, t["utt_wer_c"].to_numpy(), ones, n_boot)
    breakdown = pd.DataFrame({"before": error_breakdown(b["ref_c"], b["pred_c"]), "after": error_breakdown(t["ref_c"], t["pred_c"])})
    by_length = None
    if "audio_length" in b:
        by_length = pd.concat({"before": deletions_by_length(b, "ref_c", "pred_c"), "after": deletions_by_length(t, "ref_c", "pred_c")}, axis=1)
    better = (t["utt_wer"] < b["utt_wer"]).sum(), (t["utt_wer"] > b["utt_wer"]).sum()
    return {"overall": overall, "by_prompt_type": kinds, "by_severity": severity,
            "per_speaker": per_speaker(b, t), "bootstrap": boot, "bootstrap_cdli": boot_cdli, "breakdown": breakdown,
            "deletions_by_length": by_length, "clips_better_worse": better, "n": len(b)}


def print_validation_trajectory(summary_path, baseline_summary_csv, baseline_model):
    """Show the validation WER at each evaluation of a fine-tuning run next to the zero-shot validation baseline."""
    log = json.loads(open(summary_path).read())["log"]
    evals = [e for e in log if "eval_wer" in e]
    print("\nValidation during fine-tuning (trainer scoring, 518 clips for the full run):")
    for e in evals:
        print(f"  step {e['step']:>5}  WER {e['eval_wer'] * 100:5.1f}  CER {e['eval_cer'] * 100:5.1f}  loss {e['eval_loss']:.3f}")
    if baseline_summary_csv.exists():
        s = pd.read_csv(baseline_summary_csv)
        s = s[(s["model"] == baseline_model) & (s["split"] == "validation")] if "split" in s else s.iloc[0:0]
        if len(s):
            r = s.sort_values("clips").iloc[-1]
            print(f"  zero-shot baseline ({baseline_model}, {int(r['clips'])} validation clips): WER {r['WER']}  CER {r['CER']}")
        else:
            print("  no zero-shot validation baseline found in the summary table")


def main(a):
    base, tuned = load_pair(a.baseline, a.tuned)
    print(f"Comparing on {len(base)} clips in common: baseline {a.baseline} | tuned {a.tuned}")
    r = compare(base, tuned, a.n_boot)
    print(f"\nOverall ({r['n']} clips after dropping empty references; WER and CER in percent):\n{r['overall'].to_string()}")
    print(f"\nBy prompt type:\n{r['by_prompt_type'].to_string()}")
    print(f"\nUtterance WER by severity, speaker-averaged (3 speakers per group on test):\n{r['by_severity'].to_string()}")
    print(f"\nPer speaker:\n{r['per_speaker'].to_string(index=False)}")
    improved = int((r["per_speaker"]["change"] < 0).sum())
    print(f"\nSpeakers with a lower WER after tuning: {improved} of {len(r['per_speaker'])}")
    print(f"Clips with a lower / higher utterance WER: {r['clips_better_worse'][0]} / {r['clips_better_worse'][1]}")
    for k, v in r["bootstrap"].items():
        print(f"{k} change (tuned minus baseline): {v['change']:+.1f} points, 95% interval {v['low']:+.1f} to {v['high']:+.1f}, "
              f"tuned better in {v['share_better']}% of resamples (speakers resampled, then clips)")
    for k, v in r["bootstrap_cdli"].items():
        print(f"{k} change with the CDLI-style normaliser: {v['change']:+.1f} points, 95% interval {v['low']:+.1f} to {v['high']:+.1f}")
    print(f"\nError breakdown, CDLI-style (percent of reference words or characters):\n{r['breakdown'].to_string()}")
    if r["deletions_by_length"] is not None:
        print(f"\nWord deletions by clip length in seconds:\n{r['deletions_by_length'].to_string()}")
    out = config.RESULTS_DIR / "compare"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.label}_per_speaker.csv"
    r["per_speaker"].to_csv(path, index=False)
    print(f"\nPer-speaker table saved to {path}")
    if a.run_summary:
        print_validation_trajectory(a.run_summary, config.RESULTS_DIR / "zero_shot_summary.csv", a.baseline_model)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="per-clip CSV of the baseline, e.g. results/zero_shot/w2vbert-ky.csv")
    ap.add_argument("--tuned", required=True, help="per-clip CSV of the tuned model, e.g. results/finetune/w2vbert-ky-ft_test.csv")
    ap.add_argument("--label", default="comparison", help="name for the saved per-speaker table")
    ap.add_argument("--run_summary", default=None, help="the run's summary.json, to print the validation trajectory")
    ap.add_argument("--baseline_model", default="w2vbert-ky", help="model name of the zero-shot validation baseline")
    ap.add_argument("--n_boot", type=int, default=2000)
    main(ap.parse_args())
