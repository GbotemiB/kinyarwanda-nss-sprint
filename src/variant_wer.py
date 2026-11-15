# How much of the WER comes from transcription conventions (spelling and word spacing) and not from the model?
# Learned from the TRAIN transcripts only, so no test reference is used to build the rules:
#   1. Spacing: a word pair "a b" is joined into "ab" when both forms are written in train (for example "mu muhanda" and "mumuhanda").
#   2. Spelling: several speakers read the same text-prompt sentence, and different transcribers wrote it down. Words that one
#      transcript has where another transcript of the SAME sentence has a similar word (for example "pariki" and "parike") are
#      variants when this happens often enough. Variants are mapped to the form that is most frequent in train.
# Both rules are applied to the reference and the hypothesis alike, then WER is computed again. The drop is an estimate of the
# convention share of the WER. It is not a CDLI-comparable number, and a few mapped pairs may be real different words: check the
# printed pairs with a Kinyarwanda speaker before reporting.
# Usage: pixi run python src/variant_wer.py --csvs results/zero_shot/w2vbert-ky-ft-3ep.csv results/zero_shot/nemo-ctc-lr1e-4.csv
import argparse
import collections
import itertools
from pathlib import Path

import jiwer
import pandas as pd

import config
import results_store
import rover
import scoring

OUT_DIR = config.RESULTS_DIR / "variants"


def join_pairs(texts, min_count=2):
    """Word pairs (a, b) written as two words AND as the one word a+b in the texts, each form at least min_count times."""
    words = collections.Counter(w for t in texts for w in t.split())
    pairs = collections.Counter(p for t in texts for p in zip(t.split(), t.split()[1:]))
    return {(a, b) for (a, b), c in pairs.items() if c >= min_count and words[a + b] >= min_count}


def join_words(words, pairs):
    """Join neighbouring words left to right wherever the pair is in `pairs`."""
    out, i = [], 0
    while i < len(words):
        if i + 1 < len(words) and (words[i], words[i + 1]) in pairs:
            out.append(words[i] + words[i + 1])
            i += 2
        else:
            out.append(words[i])
            i += 1
    return out


def similarity(a, b):
    """1 minus the character edit distance divided by the longer length (1.0 means equal)."""
    distance = sum(1 for x, y in rover.align(list(a), list(b)) if x != y)
    return 1 - distance / max(len(a), len(b))


def variant_pairs(groups, join, min_count=3, min_similarity=0.6):
    """Substitution pairs between transcripts of the same sentence, counted over all transcript pairs of all groups. Keeps pairs of
    similar words seen at least min_count times. `groups` is a list of lists of transcripts (one list per text prompt)."""
    counts = collections.Counter()
    for group in groups:
        tokens = [join_words(t.split(), join) for t in group]
        for x, y in itertools.combinations(tokens, 2):
            for a, b in rover.align(x, y):
                if a and b and a != b and similarity(a, b) >= min_similarity:
                    counts[tuple(sorted((a, b)))] += 1
    return {p: c for p, c in counts.items() if c >= min_count}


def canonical_map(pairs, frequency):
    """Map every word of a variant class (pairs linked together) to the class member that is most frequent in train."""
    parent = {}

    def root(w):
        parent.setdefault(w, w)
        while parent[w] != w:
            parent[w] = parent[parent[w]]
            w = parent[w]
        return w

    for a, b in pairs:
        parent[root(a)] = root(b)
    classes = collections.defaultdict(list)
    for w in list(parent):
        classes[root(w)].append(w)
    mapping = {}
    for members in classes.values():
        best = max(sorted(members), key=lambda w: frequency[w])
        mapping.update({w: best for w in members})
    return mapping


def canonicalise(text, join, mapping):
    return " ".join(mapping[w] if w in mapping else w for w in join_words(text.split(), join))


def wer(refs, hyps):
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return round(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]) * 100, 1)


def rules_from_metadata(metadata, min_count=3, min_similarity=0.6):
    """Join pairs, variant pairs and the canonical map, from the train transcripts only (text prompts give the same-sentence groups)."""
    train = metadata[metadata["split"] == "train"].copy()
    train["text"] = train["transcription"].map(scoring.normalise_cdli)
    join = join_pairs(list(train["text"]))
    groups = [list(g) for _, g in train[train["prompt_type"] == "text prompt"].groupby("prompt_id")["text"]]
    pairs = variant_pairs(groups, join, min_count, min_similarity)
    frequency = collections.Counter(w for t in train["text"] for w in join_words(t.split(), join))
    return join, pairs, canonical_map(pairs, frequency)


def main(a):
    from huggingface_hub import hf_hub_download

    metadata = pd.read_csv(hf_hub_download(config.KY_REPO, "metadata.csv", repo_type="dataset", token=config.get_secret("HF_TOKEN")))
    join, pairs, mapping = rules_from_metadata(metadata, a.min_count, a.min_similarity)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sorted(join), columns=["first", "second"]).to_csv(OUT_DIR / "join_pairs.csv", index=False)
    table = pd.DataFrame([(x, y, c, mapping[x]) for (x, y), c in pairs.items()], columns=["word_a", "word_b", "count", "mapped_to"])
    table.sort_values("count", ascending=False).to_csv(OUT_DIR / "variant_pairs.csv", index=False)
    print(f"Rules from train: {len(join)} join pairs, {len(pairs)} spelling variant pairs, {len(set(mapping.values()))} variant classes "
          f"(largest {max(collections.Counter(mapping.values()).values()) if mapping else 0} words). Saved in {OUT_DIR}")
    print("Most frequent variant pairs (check them):\n" + table.sort_values("count", ascending=False).head(25).to_string(index=False))
    rows = []
    for path in a.csvs:
        df = pd.read_csv(results_store.local_csv(path), keep_default_na=False)
        refs, hyps = list(df["reference"].map(scoring.normalise_cdli)), list(df["prediction"].map(scoring.normalise_cdli))
        joined = (lambda t: " ".join(join_words(t.split(), join)))
        rows.append({"system": Path(path).stem, "WER_cdli": wer(refs, hyps),
                     "WER_spacing_tolerant": wer([joined(r) for r in refs], [joined(h) for h in hyps]),
                     "WER_variant_tolerant": wer([canonicalise(r, join, mapping) for r in refs], [canonicalise(h, join, mapping) for h in hyps])})
    out = pd.DataFrame(rows)
    out["share_from_conventions_%"] = (100 * (out["WER_cdli"] - out["WER_variant_tolerant"]) / out["WER_cdli"]).round(1)
    print("\n" + out.to_string(index=False))
    out.to_csv(OUT_DIR / "variant_wer_summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="per-clip result CSVs to score")
    ap.add_argument("--min_count", type=int, default=3, help="a spelling pair must be seen this often between transcripts of one sentence")
    ap.add_argument("--min_similarity", type=float, default=0.6, help="character similarity (0 to 1) a spelling pair needs")
    main(ap.parse_args())
