# Phrase lists for the app's phrase mode (the person says a phrase, the app shows the closest phrases from a list).
# Two groups per language:
#   1. Everyday phrases from the Wikivoyage Kinyarwanda phrasebook (CC BY-SA, volunteer-written, NOT checked by a Kinyarwanda speaker):
#      English and Kinyarwanda pairs, so the same list serves the English app. Written to app/phrases/<language>_everyday.csv.
#   2. The read sentences (text prompts) of the CDLI train split, so results can be compared with our test numbers. These are dataset
#      transcripts, which the CDLI terms do not allow to share: written to data/phrases/<language>_cdli.csv (git-ignored), rebuilt from
#      the gated dataset on each machine.
# Phrase mode can only tell phrases apart if they are written differently: pairs that are the same after normalising are merged (their
# meanings joined), and pairs that are very similar are printed so they can be checked.
# Usage: pixi run python src/build_phrases.py [--similar 0.8]
import argparse
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

import config
import phrase_match
import scoring

WIKIVOYAGE_URL = "https://en.wikivoyage.org/w/api.php?action=parse&page=Kinyarwanda_phrasebook&prop=wikitext&format=json"
ATTRIBUTION = "Wikivoyage, Kinyarwanda phrasebook (https://en.wikivoyage.org/wiki/Kinyarwanda_phrasebook), CC BY-SA"
APP_DIR = config.ROOT / "app" / "phrases"
PRIVATE_DIR = config.DATA_DIR / "phrases"
# Sections that are lists of words or numbers, not phrases a person would say to be understood.
SKIP_SECTIONS = {"numbers", "time", "clock time", "duration", "days", "months", "colors", "colours", "writing time and date",
                 "pronunciation guide", "vowels", "consonants", "common diphthongs", "learning more", "phrase list",
                 # Written for tourists (foreign currencies, embassies, alcohol, car hire, hotels): not the daily needs of the app's users.
                 "bars", "lodging", "authority", "driving"}


def fetch_wikitext(cache=PRIVATE_DIR / "wikivoyage_kinyarwanda.json"):
    """The phrasebook's wiki text, downloaded once (Wikivoyage asks for a descriptive user agent)."""
    cache = Path(cache)
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(WIKIVOYAGE_URL, headers={"User-Agent": "kinyarwanda-nss-sprint research script"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            cache.write_bytes(reply.read())
    return json.loads(cache.read_text(encoding="utf-8"))["parse"]["wikitext"]["*"]


def clean_wiki(text):
    """Wiki markup out: links keep their label, bold and italic marks go, <small> and similar tags go."""
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text).replace("'''", "").replace("''", "")
    return " ".join(text.split())


def kinyarwanda_part(text):
    """The phrase itself from a Kinyarwanda line: the text before the first pronunciation hint "(" and before a second alternative."""
    text = clean_wiki(text.split("(")[0])
    first = re.match(r"(.+?[.!?])(\s|$)", text)  # "Muraho. Mwaramutse." -> "Muraho." (alternatives follow the first sentence)
    return (first.group(1) if first else text).strip()


def english_part(text):
    """The English meaning: wiki markup and usage notes in brackets removed ("Excuse me. (getting attention)" -> "Excuse me.")."""
    return clean_wiki(re.sub(r"\(''.*?''\)|\([^)]*\)", "", text)).strip()


def parse_phrasebook(wikitext):
    """(topic, English, Kinyarwanda) for every "; English" line followed by ": Kinyarwanda", outside the skipped sections and the
    infoboxes (signs, body parts: single words)."""
    rows, topic, in_box = [], "", 0
    lines = wikitext.splitlines()
    for i, line in enumerate(lines):
        heading = re.match(r"^=+\s*(.*?)\s*=+$", line.strip())
        if heading:
            topic = heading.group(1)
            continue
        in_box += line.count("{{") - line.count("}}")
        if in_box > 0 or line.count("{{") or topic.lower() in SKIP_SECTIONS:
            continue
        if line.startswith(";") and i + 1 < len(lines) and lines[i + 1].startswith(":"):
            english, kinyarwanda = english_part(line[1:]), kinyarwanda_part(lines[i + 1][1:])
            # Left out: blanks to fill in ("My name is ___", "[well]") and slash alternatives ("a beer/two beers"): nobody says them as written.
            if english and kinyarwanda and not any(mark in english + kinyarwanda for mark in ("_", "...", "/", "[")):
                rows.append({"topic": topic, "english": english, "kinyarwanda": kinyarwanda})
    return rows


def merge_same(rows, key):
    """Rows whose `key` text is the same after normalising become one row; the other column's texts are joined with " / "."""
    other = "english" if key == "kinyarwanda" else "kinyarwanda"
    merged = {}
    for row in rows:
        norm = phrase_match.fluent_norm(row[key])
        if not norm:
            continue
        if norm in merged:
            if row[other] not in merged[norm][other].split(" / "):
                merged[norm][other] += " / " + row[other]
        else:
            merged[norm] = dict(row)
    return list(merged.values())


def similar_pairs(texts, threshold):
    """Pairs of phrases (after normalising) at least `threshold` similar by edit distance: phrase mode may confuse them."""
    norm = [phrase_match.fluent_norm(t) for t in texts]
    return [(texts[i], texts[j], round(Levenshtein.normalized_similarity(norm[i], norm[j]), 2))
            for i in range(len(texts)) for j in range(i + 1, len(texts))
            if Levenshtein.normalized_similarity(norm[i], norm[j]) >= threshold]


def everyday_list(rows, language):
    """The everyday list of one language: the phrase in that language and its meaning in the other."""
    key = "kinyarwanda" if language == "ky" else "english"
    out = pd.DataFrame(merge_same(rows, key))
    out = out.rename(columns={key: "phrase", ("english" if language == "ky" else "kinyarwanda"): "meaning"})
    out["source"] = "wikivoyage"
    return out[["phrase", "meaning", "topic", "source"]]


def cdli_list(language):
    """The canonical text of each read sentence (text prompt) of the CDLI train split. Private: dataset transcripts."""
    from huggingface_hub import hf_hub_download

    metadata = pd.read_csv(hf_hub_download(config.REPOS[language], "metadata.csv", repo_type="dataset", token=config.get_secret("HF_TOKEN")))
    train = phrase_match.text_prompts_only(metadata[metadata["split"] == "train"])
    _, _, canonical = phrase_match.build_bank(train)
    return pd.DataFrame({"phrase": list(canonical.values()), "meaning": "", "topic": "CDLI read sentence", "source": "cdli"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--similar", type=float, default=0.8, help="print phrase pairs at least this similar")
    a = ap.parse_args()
    rows = parse_phrasebook(fetch_wikitext())
    APP_DIR.mkdir(parents=True, exist_ok=True)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    (APP_DIR / "ATTRIBUTION.txt").write_text(f"The everyday phrases come from {ATTRIBUTION}.\n"
                                             "Volunteer-written; not yet checked by a Kinyarwanda speaker.\n", encoding="utf-8")
    for language in ("ky", "en"):
        everyday = everyday_list(rows, language)
        everyday.to_csv(APP_DIR / f"{language}_everyday.csv", index=False)
        cdli = cdli_list(language)
        cdli.to_csv(PRIVATE_DIR / f"{language}_cdli.csv", index=False)
        print(f"{language}: {len(everyday)} everyday phrases in {everyday['topic'].nunique()} topics "
              f"({dict(everyday['topic'].value_counts())}), {len(cdli)} CDLI read sentences")
        pairs = similar_pairs(list(everyday["phrase"]), a.similar)
        print(f"{language}: {len(pairs)} everyday pairs at least {a.similar} similar: {pairs}")


if __name__ == "__main__":
    main()
