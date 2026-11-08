# Text for a word language model (KenLM) that helps CTC decoding. Two sources, both cleaned like our training targets (train_data.clean_label):
#   1. Kinyarwanda sentences of the public Common Voice repository (sentence text, which Common Voice publishes under CC0; licence still to be
#      confirmed in CLAUDE.md), downloaded into data/lm_text/cv_rw/.
#   2. The transcripts of the train split. Never dev, test or extra.
# The train transcripts also hold the sentences that speakers read in the text prompts, and the same prompts appear in test. So a model
# built on them knows the text-prompt sentences (that is phrase mode). Judge the language model on picture-prompt clips for open speech.
# With --extra (Kinyarwanda only) a third corpus, `big`, adds public Kinyarwanda text to the mix, for words that the train transcripts and
# Common Voice do not have (mentor feedback step 9). Sources and licences (checked on Hugging Face, 8 Nov 2026), see EXTRA_SOURCES:
# Kinyarwanda Wikipedia (CC BY-SA 3.0), KINNEWS news articles (MIT), the Kinyarwanda side of Digital Umuganda's translation corpus
# (CC BY 4.0) and the Rwanda Biomedical Centre health texts of Digital Umuganda (CC BY 2.0; its GPT-generated file is left out).
# The report shows how many dev and test sentences each corpus holds word for word: a public text that holds the CDLI prompts would
# make the test look better for the wrong reason.
# This script only writes the text files and a report. The language model itself is built from them (see CLAUDE.md, section 15).
# Usage: pixi run python src/lm_corpus.py [--fetch] [--train_weight 20] [--extra]
#        Rwandan English: add --language en (Common Voice English sentences, English train transcripts, written to data/lm_text_en/)
import argparse
import collections
import re
import urllib.request
from pathlib import Path

import config
import train_data

CV_BASE = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/rw/"
CV_FILES = ["sentence-collector.txt", "partner.rw.txt"] + [f"partner-{n}.rw.txt" for n in range(2, 19)]
LM_DIR = config.DATA_DIR / "lm_text"
# Common Voice English sentence files (about 100 MB, mostly Wikipedia sentences; listed on 7 Nov 2026, the LICENSE file left out)
CV_BASE_EN = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/en/"
CV_FILES_EN = ["sentence-collector.txt", "wiki.en.txt", "wiki.en.rerun-2021-11.txt", "DNGros.txt", "DictionaryofForeignPhrases.txt",
               "RLarissa.txt", "activate.txt", "ajaydee.txt", "bavencope.txt", "elleo.txt", "est31.txt", "fxvoice-cues.txt", "harvsents.txt",
               "james_fortune.txt", "jf99.txt", "kieran_drew.txt", "mlennox.txt", "pro.gadget.txt", "reinhart1010.txt",
               "singleword-benchmark.txt", "thehowl.txt", "tlcoles.txt", "tww.id.au.proverbs.txt"]
# name -> (Hugging Face dataset, files, how to read them). "parquet:<column>": a text column; "tsv:0": the first tab-separated field
# (the Kinyarwanda side); "lines": one text per line.
EXTRA_SOURCES = {
    "wikipedia": ("wikimedia/wikipedia", ["20231101.rw/train-00000-of-00001.parquet"], "parquet:text"),
    "kinnews": ("mteb/KinNewsClassification", ["kinnews_cleaned/train-00000-of-00001.parquet", "kinnews_cleaned/test-00000-of-00001.parquet"],
                "parquet:text"),
    "umuganda_mt": ("DigitalUmuganda/kinyarwanda-english-machine-translation-dataset",
                    ["kinyarwanda-english-corpus.tsv", "kinyarwanda-english-corpus2.tsv", "kinyarwanda-english-corpus3.tsv"], "tsv:0"),
    "umuganda_health": ("DigitalUmuganda/Monolingual_health_dataset", ["rbc_kinyarwanda_health_dataset.txt"], "lines"),
}


def split_sentences(text):
    """Long texts (articles) into sentences: at line breaks and after . ! or ? followed by a space."""
    return [part for line in str(text).splitlines() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]


def read_text_file(path):
    """Some of the files are not UTF-8 (Windows-1252): fall back to it rather than fail."""
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_source(paths, how):
    """The raw texts of one source (before cleaning)."""
    import pandas as pd

    kind, _, field = how.partition(":")
    texts = []
    for path in paths:
        if kind == "parquet":
            texts += pd.read_parquet(path, columns=[field])[field].astype(str).tolist()
        elif kind == "tsv":
            texts += [line.split("\t")[int(field)] for line in read_text_file(path).splitlines() if line.strip()]
        else:
            texts += read_text_file(path).splitlines()
    return texts


def fetch_extra(token=None):
    """{source name: cleaned sentences} for every EXTRA_SOURCES entry (downloaded into the Hugging Face cache)."""
    from huggingface_hub import hf_hub_download

    out = {}
    for name, (repo, files, how) in EXTRA_SOURCES.items():
        paths = [hf_hub_download(repo, f, repo_type="dataset", token=token) for f in files]
        out[name] = clean_lines(sentence for text in read_source(paths, how) for sentence in split_sentences(text))
    return out


def dedupe(lines, seen=None):
    """Lines in order with repeats removed (and lines already in `seen`, which is updated)."""
    seen = set() if seen is None else seen
    out = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def language_paths(language):
    """(Common Voice URL folder, file names, default sentence folder, default output folder) for a language."""
    if language == "ky":
        return CV_BASE, CV_FILES, LM_DIR / "cv_rw", LM_DIR
    out = config.DATA_DIR / f"lm_text_{language}"
    return CV_BASE_EN, CV_FILES_EN, out / "cv_en", out


def fetch_cv(folder, base=CV_BASE, files=CV_FILES):
    """Download the Common Voice sentence files that are not in the folder yet. Returns the paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        target = folder / name
        if not target.exists():
            with urllib.request.urlopen(base + name, timeout=120) as reply:
                target.write_bytes(reply.read())
    return [folder / name for name in files]


def clean_lines(lines):
    """Clean every line like a training target and drop the lines that end up empty."""
    cleaned = (train_data.clean_label(line) for line in lines)
    return [line for line in cleaned if line]


def read_cv(folder, files=CV_FILES):
    """The cleaned sentences of the Common Voice files, one list in file order, duplicates removed (first one kept)."""
    seen, out = set(), []
    for name in files:
        for line in clean_lines(Path(folder, name).read_text(encoding="utf-8").splitlines()):
            if line not in seen:
                seen.add(line)
                out.append(line)
    return out


def split_transcripts(metadata, split):
    """Cleaned transcripts of one split from the dataset metadata table (columns `split` and `transcription`)."""
    return clean_lines(metadata.loc[metadata["split"] == split, "transcription"])


def mix(cv_lines, train_lines, train_weight):
    """Common Voice lines once, then the train transcripts `train_weight` times (a count-based weight: lmplz has no weights)."""
    assert train_weight >= 1, "train_weight must be at least 1"
    return list(cv_lines) + list(train_lines) * train_weight


def vocabulary(lines):
    return collections.Counter(word for line in lines for word in line.split())


def leakage_report(corpus_lines, reference_lines):
    """How much of the evaluation text the corpus already holds: whole sentences that are identical, and the share of reference
    words that are not in the corpus (the out-of-vocabulary rate, which limits what a language model can add)."""
    corpus_sentences, vocab = set(corpus_lines), vocabulary(corpus_lines)
    words = [word for line in reference_lines for word in line.split()]
    return {"sentences": len(reference_lines), "identical_sentences": sum(line in corpus_sentences for line in reference_lines),
            "words": len(words), "oov_percent": round(100 * sum(word not in vocab for word in words) / len(words), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", choices=["ky", "en"], default="ky", help="ky: Kinyarwanda; en: Rwandan English")
    ap.add_argument("--cv_dir", default=None, help="folder of the Common Voice sentence files (default: by language)")
    ap.add_argument("--out", default=None, help="output folder (default: data/lm_text for ky, data/lm_text_en for en)")
    ap.add_argument("--fetch", action="store_true", help="download the Common Voice sentence files first")
    ap.add_argument("--train_weight", type=int, default=20, help="the train transcripts are repeated this many times in the mixed corpus")
    ap.add_argument("--extra", action="store_true", help="Kinyarwanda only: also write corpus_big_w<weight>.txt with the EXTRA_SOURCES text")
    a = ap.parse_args()
    assert not (a.extra and a.language != "ky"), "--extra is for Kinyarwanda only"

    import pandas as pd
    from huggingface_hub import hf_hub_download

    base, files, cv_dir, out_dir = language_paths(a.language)
    cv_dir, out_dir = a.cv_dir or cv_dir, a.out or out_dir
    if a.fetch:
        fetch_cv(cv_dir, base, files)
    cv = read_cv(cv_dir, files)
    metadata = pd.read_csv(hf_hub_download(config.REPOS[a.language], "metadata.csv", repo_type="dataset", token=config.get_secret("HF_TOKEN")))
    train = split_transcripts(metadata, "train")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus_cv.txt").write_text("\n".join(cv) + "\n", encoding="utf-8")
    (out / "corpus_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / f"corpus_mix_w{a.train_weight}.txt").write_text("\n".join(mix(cv, train, a.train_weight)) + "\n", encoding="utf-8")
    # Dev transcripts (cleaned) for comparing language models by perplexity. The test transcripts are not written anywhere on purpose.
    (out / "dev_refs.txt").write_text("\n".join(split_transcripts(metadata, "dev")) + "\n", encoding="utf-8")
    print(f"Common Voice: {len(cv)} unique sentences, {sum(len(line.split()) for line in cv)} words, vocabulary {len(vocabulary(cv))}")
    print(f"Train transcripts: {len(train)} lines, {sum(len(line.split()) for line in train)} words, vocabulary {len(vocabulary(train))}")
    for name, lines in (("Common Voice", cv), ("train", train), ("both", cv + train)):
        for split in ("validation", "test"):
            reference = split_transcripts(metadata, "dev" if split == "validation" else split)
            print(f"{name:>12} corpus against {split:>10} references: {leakage_report(lines, reference)}")
    print(f"Wrote corpus_cv.txt, corpus_train.txt, corpus_mix_w{a.train_weight}.txt and dev_refs.txt in {out}")
    if a.extra:
        sources = fetch_extra(config.get_secret("HF_TOKEN"))
        seen = set(cv)
        extra = []
        for name, lines in sources.items():
            new_lines = dedupe(lines, seen)
            extra += new_lines
            print(f"{name}: {len(lines)} sentences, {len(new_lines)} new, {sum(len(l.split()) for l in new_lines)} words, "
                  f"vocabulary {len(vocabulary(lines))}")
        (out / "corpus_extra.txt").write_text("\n".join(extra) + "\n", encoding="utf-8")
        (out / f"corpus_big_w{a.train_weight}.txt").write_text("\n".join(mix(cv + extra, train, a.train_weight)) + "\n", encoding="utf-8")
        for name, lines in (("extra", extra), ("cv+extra", cv + extra), ("big", cv + extra + train)):
            for split in ("validation", "test"):
                reference = split_transcripts(metadata, "dev" if split == "validation" else split)
                print(f"{name:>12} corpus against {split:>10} references: {leakage_report(lines, reference)}")
        print(f"Wrote corpus_extra.txt and corpus_big_w{a.train_weight}.txt in {out}")


if __name__ == "__main__":
    main()
