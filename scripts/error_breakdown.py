# Where the errors come from, for the paper's main Kinyarwanda systems (test, CDLI-style normaliser, loop-fixed text):
#   1. error types in WER points (near, mid and far substitutions, deletions, insertions; src/error_analysis.py), all clips and read
#      sentences (text prompts) only, and the deletion points on read sentences that are written stutter repetitions (a reference word
#      that repeats or starts the next word, the phrase_match rule);
#   2. error rate of reference words by how often the word occurs in the train transcripts (0, 1-4, 5-49, 50+), and each bin's share
#      of test words. A word counts as wrong when the alignment substitutes or deletes it;
#   3. pooled WER on clips cut at the 25-second app limit (audio 24.5 s or longer) against the other clips.
# Writes results/analysis/error_breakdown.csv (one row per system and measure). Prints no transcripts.
# Usage: pixi run python scripts/error_breakdown.py
import collections
import sys
from pathlib import Path

import jiwer
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import error_analysis  # noqa: E402
import phrase_match  # noqa: E402
import results_store  # noqa: E402
import rover  # noqa: E402
import scoring  # noqa: E402

SYSTEMS = {"Conformer-CTC": "nemo-ctc-ky-ft-10ep", "w2v-BERT": "w2vbert-ky-ft-10ep", "CDLI Whisper large": "whisper-ky-cdli"}
BINS = [("0", 0, 0), ("1-4", 1, 4), ("5-49", 5, 49), ("50+", 50, 10**9)]
CUT_SECONDS = 24.5

meta = pd.read_csv(hf_hub_download(config.REPOS["ky"], "metadata.csv", repo_type="dataset"))
train_counts = collections.Counter(w for t in meta.loc[meta["split"] == "train", "transcription"] for w in scoring.normalise_cdli(str(t)).split())


def repetition_deletions(refs, hyps):
    """Deleted reference words that are written stutter repetitions, in percent of all reference words."""
    n_words, n_rep = 0, 0
    for ref, hyp in zip(refs, hyps):
        r = ref.split()
        n_words += len(r)
        rep_pos = {i for i in range(len(r) - 1) if phrase_match._is_rep(r[i], r[i + 1])}
        i = 0
        for a, b in rover.align(r, hyp.split()):
            if a:
                if not b and i in rep_pos:
                    n_rep += 1
                i += 1
    return round(100 * n_rep / n_words, 1)


def by_frequency(refs, hyps):
    wrong, total = collections.Counter(), collections.Counter()
    for ref, hyp in zip(refs, hyps):
        for a, b in rover.align(ref.split(), hyp.split()):
            if not a:
                continue
            c = train_counts[a]
            name = next(n for n, lo, hi in BINS if lo <= c <= hi)
            total[name] += 1
            wrong[name] += a != b
    all_words = sum(total.values())
    return {n: (round(100 * total[n] / all_words, 1), round(100 * wrong[n] / total[n], 1)) for n, _, _ in BINS}


rows = []
for label, run in SYSTEMS.items():
    df = scoring.prepare(pd.read_csv(results_store.local_csv(f"results/zero_shot/{run}.csv"), keep_default_na=False))
    text = df[df["prompt_type"] == "text prompt"]
    add = lambda measure, value: rows.append({"system": label, "run": run, "measure": measure, "value": value})
    for scope, part in (("all", df), ("text", text)):
        for k, v in error_analysis.error_types(part["ref_c"], part["pred_c"]).items():
            add(f"{scope}: {k} (WER points)", v)
    add("text: deletions that are written repetitions (WER points)", repetition_deletions(text["ref_c"], text["pred_c"]))
    for name, (share, err) in by_frequency(df["ref_c"], df["pred_c"]).items():
        add(f"train count {name}: share of test words (%)", share)
        add(f"train count {name}: wrong (%)", err)
    cut = df["audio_length"] >= CUT_SECONDS
    add("clips cut at 25 s (n)", int(cut.sum()))
    add("clips cut at 25 s: pooled WER", round(100 * jiwer.wer(list(df.loc[cut, "ref_c"]), list(df.loc[cut, "pred_c"])), 1))
    add("other clips: pooled WER", round(100 * jiwer.wer(list(df.loc[~cut, "ref_c"]), list(df.loc[~cut, "pred_c"])), 1))
    add("pooled WER (check)", round(100 * jiwer.wer(list(df["ref_c"]), list(df["pred_c"])), 1))

out = pd.DataFrame(rows)
path = ROOT / "results" / "analysis" / "error_breakdown.csv"
out.to_csv(path, index=False)
print(out.pivot(index="measure", columns="system", values="value").to_string())
print("saved", path)
