# How much English and French is in the Kinyarwanda test references, and how often the models get those words right (mentor feedback
# step 3). No training: it reads the per-clip result files.
# A reference word counts as English or French when it has at least 4 letters, is among the --top most frequent words of that language
# (FrequencyWords 2018, OpenSubtitles, CC BY-SA 4.0), and is at least --ratio times more frequent there than in Kinyarwanda text
# (Kinyarwanda Common Voice sentences, 8.5 million words). The frequency condition keeps out Kinyarwanda words that are also foreign words
# ("data", "mama", "hari"), and short stutter fragments are kept out by the length.
# Swahili is NOT counted: tried on 8 Nov 2026 with Common Voice Swahili sentences, most hits were ordinary Kinyarwanda words or names
# ("hasa", "sita", "kazi", "soko", "nyama"); the two Bantu languages share too many words for a word-list method.
# This is a word-list estimate, not language identification: loanwords written the Kinyarwanda way ("telefone") are not found, and a
# few Kinyarwanda words still pass ("make", "beka"). The script prints the words found so they can be checked.
# Words are scored after the CDLI-style normaliser. Per-word correctness comes from the word alignment of each clip (a reference word is
# right when it is aligned to the same word). Only aggregate numbers are saved (results/analysis/code_switch.csv); the word lists are
# printed, not saved, because they come from the test transcripts.
# Usage: pixi run python src/code_switch.py --csvs results/zero_shot/w2vbert-ky-ft-3ep.csv results/zero_shot/nemo-ctc-lr1e-4.csv
import argparse
import collections
import urllib.request
from pathlib import Path

import jiwer
import pandas as pd

import config
import scoring

FREQ_URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/{lang}/{lang}_50k.txt"
WORD_DIR = config.DATA_DIR / "code_switch"
CV_RW = config.DATA_DIR / "lm_text" / "corpus_cv.txt"


def download(url, target):
    target = Path(target)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as reply:
            target.write_bytes(reply.read())
    return target


def counts_from_text(lines):
    """Word counts after the CDLI-style normaliser (so they match the scored references)."""
    return collections.Counter(w for line in lines for w in scoring.normalise_cdli(line).split())


def frequency_list(path):
    """FrequencyWords file ("word count" per line) -> Counter, words normalised like the references."""
    out = collections.Counter()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        word, _, count = line.rpartition(" ")
        for w in scoring.normalise_cdli(word).split():
            out[w] += int(count)
    return out


def top_words(counts, top):
    return {w for w, _ in counts.most_common(top)}


def foreign_lexicons(lists, kinyarwanda_counts, top, ratio, min_len=4):
    """{language: set of words} among the `top` words of the language, at least `ratio` times more frequent there than in Kinyarwanda
    (relative frequencies; +1 on the Kinyarwanda count so unseen words compare fairly). A word in several lists goes to the first."""
    out, taken = {}, set()
    n_rw = sum(kinyarwanda_counts.values())
    for lang, counts in lists.items():
        n = sum(counts.values())
        words = {w for w in top_words(counts, top)
                 if len(w) >= min_len and counts[w] / n > ratio * (kinyarwanda_counts[w] + 1) / n_rw} - taken
        out[lang] = words
        taken |= words
    return out


def word_correctness(ref, hyp):
    """For each word of the (already normalised) reference: True if the alignment matches it to the same word."""
    ref_words = ref.split()
    if not ref_words:
        return []
    right = [False] * len(ref_words)
    if not hyp.split():
        return right
    out = jiwer.process_words(ref, hyp)
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                right[i] = True
    return right


def language_of(word, lexicons):
    for lang, words in lexicons.items():
        if word in words:
            return lang
    return "kinyarwanda"


def analyse(df, lexicons):
    """Per language: reference words, clips with at least one such word, and the share of those words a model got wrong."""
    words, wrong, clips = collections.Counter(), collections.Counter(), collections.defaultdict(set)
    for _, row in df.iterrows():
        ref, hyp = scoring.normalise_cdli(row["reference"]), scoring.normalise_cdli(row["prediction"])
        for word, ok in zip(ref.split(), word_correctness(ref, hyp)):
            lang = language_of(word, lexicons)
            words[lang] += 1
            wrong[lang] += not ok
            clips[lang].add(row["audio_id"])
    total = sum(words.values())
    return [{"language": lang, "words": words[lang], "word_share_percent": round(100 * words[lang] / total, 2),
             "clips": len(clips[lang]), "clip_share_percent": round(100 * len(clips[lang]) / df["audio_id"].nunique(), 1),
             "word_error_percent": round(100 * wrong[lang] / words[lang], 1) if words[lang] else None}
            for lang in ["kinyarwanda", *lexicons]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True, help="per-clip test result files of the models to compare")
    ap.add_argument("--top", type=int, default=20000, help="most frequent words per foreign language")
    ap.add_argument("--ratio", type=float, default=5.0, help="how many times more frequent in the foreign language than in Kinyarwanda")
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "analysis" / "code_switch.csv"))
    a = ap.parse_args()
    assert CV_RW.exists(), f"{CV_RW} is missing: run src/lm_corpus.py --fetch first"
    rw = counts_from_text(CV_RW.read_text(encoding="utf-8").splitlines())
    lists = {name: frequency_list(download(FREQ_URL.format(lang=code), WORD_DIR / f"{code}_50k.txt"))
             for name, code in (("english", "en"), ("french", "fr"))}
    lexicons = foreign_lexicons(lists, rw, a.top, a.ratio)
    rows = []
    for i, path in enumerate(a.csvs):
        df = pd.read_csv(path, keep_default_na=False)
        if i == 0:  # the references are the same in every file: print the words found once
            found = collections.Counter(w for ref in df["reference"] for w in scoring.normalise_cdli(ref).split())
            for lang, words in lexicons.items():
                common = [(w, c) for w, c in found.most_common() if w in words][:30]
                print(f"{lang}: {sum(c for w, c in found.items() if w in words)} words, {len([w for w in found if w in words])} types; "
                      f"most common: {common}")
        for r in analyse(df, lexicons):
            rows.append({"model": Path(path).stem, **r})
    table = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
