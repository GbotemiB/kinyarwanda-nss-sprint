# Word-level voting over several systems (ROVER, Fiscus 1997, in its simple "pivot" form) and the best-of oracle.
# Every hypothesis is aligned word by word to one pivot system. The aligned words form slots (one per pivot word, plus slots for words
# the others put between pivot words). Each slot takes the word most systems agree on; an empty vote means "no word here". On a tie
# the pivot's choice wins. This measures how much the systems' errors differ: if voting gains little, they make the same mistakes.
# The oracle picks, per clip, the system with the fewest word errors (it looks at the reference, so it is a ceiling, not a method).
# Texts are normalised with the CDLI-style normaliser first, and the scores use the same normaliser. The output texts have no
# apostrophes (n'abantu becomes nabantu), so only the _cdli columns are fair for them: the plain normaliser counts false errors.
# Usage: pixi run python src/rover.py --csvs results/zero_shot/nemo-ctc-lr1e-4.csv results/zero_shot/w2vbert-ky-ft-3ep.csv \
#            results/zero_shot/whisper-ky-cdli.csv --label rover-nemo-w2v-whisper
import argparse
import collections
from pathlib import Path

import jiwer
import pandas as pd

import config
import results_store
import scoring
import zero_shot


def align(a, b):
    """Minimal edit-distance alignment of two word lists. Returns (word of a or None, word of b or None) pairs in order.
    On equal cost a match or substitution is preferred, then a deletion (word of a only), then an insertion."""
    n, m = len(a), len(b)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]), cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    pairs, i, j = [], n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((a[i - 1], None))
            i -= 1
        else:
            pairs.append((None, b[j - 1]))
            j -= 1
    return pairs[::-1]


def build_slots(hyps, pivot=0):
    """Slots of a confusion network: a list of lists, one word (or None) per system. Insertion slots sit before each pivot word
    (and one group after the last), the m-th inserted word of every system goes into the m-th insertion slot there."""
    base = hyps[pivot].split()
    n_sys = len(hyps)
    main = [[None] * n_sys for _ in base]
    inserts = [[] for _ in range(len(base) + 1)]  # inserts[k]: slots before pivot word k (k == len(base): after the end)
    for k, word in enumerate(base):
        main[k][pivot] = word
    for s, hyp in enumerate(hyps):
        if s == pivot:
            continue
        k, extra = 0, []
        for p_word, h_word in align(base, hyp.split()):
            if p_word is None:  # a word this system has between pivot words
                extra.append(h_word)
                continue
            for m, w in enumerate(extra):
                while len(inserts[k]) <= m:
                    inserts[k].append([None] * n_sys)
                inserts[k][m][s] = w
            extra = []
            main[k][s] = h_word
            k += 1
        for m, w in enumerate(extra):
            while len(inserts[k]) <= m:
                inserts[k].append([None] * n_sys)
            inserts[k][m][s] = w
    slots = []
    for k in range(len(base)):
        slots += inserts[k] + [main[k]]
    return slots + inserts[len(base)]


def vote(slot, pivot=0):
    """The word most systems put in this slot (None means no word). On a tie the pivot's choice wins."""
    counts = collections.Counter(slot)
    best = max(counts.values())
    if counts[slot[pivot]] == best:
        return slot[pivot]
    return next(w for w in slot if counts[w] == best)


def rover(hyps, pivot=0):
    """The voted text of several hypotheses of one clip."""
    return " ".join(w for w in (vote(s, pivot) for s in build_slots(hyps, pivot)) if w is not None)


def oracle_pick(ref, hyps):
    """Index of the hypothesis with the fewest word errors against the reference (the first one on a tie)."""
    errors = [jiwer.process_words(ref, h).wer if h else 1.0 for h in hyps]
    return min(range(len(hyps)), key=lambda i: errors[i])


def load_systems(paths):
    """The per-clip CSVs, keeping the clips all of them have, in the same order. Returns (frames, shared audio ids)."""
    frames = [pd.read_csv(results_store.local_csv(p), keep_default_na=False).set_index("audio_id") for p in paths]
    shared = sorted(set.intersection(*(set(f.index) for f in frames)))
    assert shared, "the files have no clips in common"
    frames = [f.loc[shared] for f in frames]
    for f in frames[1:]:
        assert list(f["reference"]) == list(frames[0]["reference"]), "same clip IDs but different references"
    return frames, shared


def combine(frames, pivot=0):
    """Voted and oracle texts for every clip. Texts are normalised first. Returns two lists of texts."""
    voted, picked = [], []
    for i in range(len(frames[0])):
        hyps = [scoring.normalise_cdli(f["prediction"].iloc[i]) for f in frames]
        ref = scoring.normalise_cdli(frames[0]["reference"].iloc[i])
        voted.append(rover(hyps, pivot))
        picked.append(hyps[oracle_pick(ref, hyps)] if ref else hyps[pivot])
    return voted, picked


def to_frame(base, texts):
    """Per-clip rows with the layout of the other result files, the clip details taken from `base`."""
    out = base.reset_index()[zero_shot.ROW_COLUMNS].copy()
    out["prediction"] = out["prediction_raw"] = texts
    out["loop_fixed"], out["seconds"] = False, 0.0
    return out


def main(a):
    frames, shared = load_systems(a.csvs)
    names = [Path(p).stem for p in a.csvs]
    print(f"{len(shared)} clips in common. Systems: {', '.join(names)} (pivot: {names[a.pivot]})")
    voted, picked = combine(frames, a.pivot)
    out = zero_shot.OUT_DIR
    rows = []
    for name, f in zip(names, frames):
        rows.append({"system": name, **{k: scoring.score(scoring.prepare(f.reset_index()))[k] for k in ("WER_cdli", "CER_cdli", "utt_WER_cdli")}})
    for label, texts in ((a.label, voted), (f"{a.label}-oracle", picked)):
        frame = to_frame(frames[a.pivot], texts)
        frame.to_csv(out / f"{label}.csv", index=False)
        rows.append({"system": label, **{k: scoring.score(scoring.prepare(frame))[k] for k in ("WER_cdli", "CER_cdli", "utt_WER_cdli")}})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nPer-clip files: {out / (a.label + '.csv')} and {out / (a.label + '-oracle.csv')}. The oracle looks at the reference: "
          "it is a ceiling for choosing between systems, not a method.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="per-clip result CSVs of the systems (3 or more for a real vote)")
    ap.add_argument("--pivot", type=int, default=0, help="index of the pivot system in --csvs (it wins ties)")
    ap.add_argument("--label", default="rover", help="name of the output CSVs")
    main(ap.parse_args())
