# Phrase matching check: snap each model output to the closest known training phrase.
# The phrase bank comes from the train split only, and only "text prompt" clips are used. Text prompts are
# fixed sentences that speakers read. Picture prompts are free descriptions (every recording is worded
# differently), so there is no fixed phrase to match. This tests phrase mode (known sentences, new speakers).
# It says nothing about open-vocabulary speech.
# Usage: pixi run python src/phrase_match.py <model name>      (needs results/zero_shot/<model>.csv)
import argparse
import re
from collections import Counter

import jiwer
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import config
import data
import results_store
import scoring

# Short real words that are not counted as part-word stutters (CLAUDE.md section 4).
STOP = {"mu", "i", "ku", "ni", "na", "u", "a", "ya", "ka", "ba", "ha", "kwa", "nk", "no"}
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]


def _words(text):
    return re.sub(r"[^\w' ]", " ", str(text).lower()).split()


def _is_rep(a, b):
    return a == b or (a not in STOP and len(a) < len(b) and b.startswith(a))


def fluent(text):
    """Remove written stutter repetitions ("mu mu mu gihe" -> "mu gihe", "nyo nyohereza" -> "nyohereza")."""
    w = _words(text)
    return " ".join(x for i, x in enumerate(w) if not (i + 1 < len(w) and _is_rep(x, w[i + 1])))


def fluent_norm(text):
    return scoring.normalise(fluent(text))


def text_prompts_only(df):
    return df[df["prompt_type"] == "text prompt"]


def build_bank(train):
    """Phrase bank from train rows (columns prompt_id, transcription).
    Returns (texts, prompt_ids, canonical) where texts are the unique fluent variants, prompt_ids says which
    prompt each variant belongs to, and canonical maps a prompt_id to its most common fluent text."""
    normed = train["transcription"].map(fluent_norm)
    pairs = sorted({(t, p) for t, p in zip(normed, train["prompt_id"]) if t})
    texts, prompt_ids = [t for t, _ in pairs], [p for _, p in pairs]
    canonical = {}
    for pid, group in pd.DataFrame({"p": train["prompt_id"], "t": normed}).query("t != ''").groupby("p"):
        counts = Counter(group["t"])
        canonical[pid] = sorted(counts, key=lambda t: (-counts[t], t))[0]
    return texts, prompt_ids, canonical


def match(query, texts, prompt_ids, k=5):
    """Best matching prompt for a query, with its similarity (0 to 1, from edit distance),
    and the top k distinct prompts."""
    hits = process.extract(query, texts, scorer=Levenshtein.normalized_similarity, limit=max(60, k * 12))
    top, seen = [], set()
    for _, _, idx in hits:
        pid = prompt_ids[idx]
        if pid not in seen:
            seen.add(pid)
            top.append(pid)
    best_sim = hits[0][1]
    return top[0], best_sim, top[:k]


def evaluate(df, texts, prompt_ids, canonical, query_col):
    """Add matched prompt, similarity and snapped text to df (needs columns prediction, prompt_id, reference)."""
    out = df.copy()
    queries = [fluent_norm(p) if query_col == "fluent" else scoring.normalise(p) for p in out["prediction"]]
    results = [match(q, texts, prompt_ids) for q in queries]
    out["matched_prompt"] = [r[0] for r in results]
    out["similarity"] = [r[1] for r in results]
    out["top1_ok"] = out["matched_prompt"] == out["prompt_id"]
    out["top5_ok"] = [p in r[2] for p, r in zip(out["prompt_id"], results)]
    out["snapped"] = out["matched_prompt"].map(canonical)
    out["query"] = queries
    return out


def summarise(ev):
    """Numbers for one evaluated frame. WER and CER are against the fluent reference, in percent."""
    ref = list(ev["reference"].map(fluent_norm))
    nosnap, snapped = list(ev["prediction"].map(scoring.normalise)), list(ev["snapped"])
    row = {"clips": len(ev),
           "top1_acc": round(ev["top1_ok"].mean() * 100, 1), "top5_acc": round(ev["top5_ok"].mean() * 100, 1),
           "WER_before": round(jiwer.wer(ref, nosnap) * 100, 1), "WER_after": round(jiwer.wer(ref, snapped) * 100, 1),
           "CER_before": round(jiwer.cer(ref, nosnap) * 100, 1), "CER_after": round(jiwer.cer(ref, snapped) * 100, 1)}
    for t in THRESHOLDS:
        kept = ev[ev["similarity"] >= t]
        row[f"coverage@{t}"] = round(len(kept) / len(ev) * 100, 1)
        row[f"acc@{t}"] = round(kept["top1_ok"].mean() * 100, 1) if len(kept) else None
    return row


def run(name):
    meta = pd.read_csv(data_path(), keep_default_na=False)
    meta["speaker_id"] = meta["speaker_id"].str.strip()
    train = text_prompts_only(meta[meta["split"] == "train"])
    test_speakers = set(meta[meta["split"].isin(["test", "dev", "extra"])]["speaker_id"])
    assert not (set(train["speaker_id"]) & test_speakers), "speaker overlap between train and test/dev/extra"
    texts, prompt_ids, canonical = build_bank(train)
    print(f"Phrase bank: {len(canonical)} prompts, {len(texts)} fluent variants, from {len(train)} train clips "
          f"({train['speaker_id'].nunique()} speakers, no overlap with test)")

    preds = pd.read_csv(results_store.local_csv(config.RESULTS_DIR / "zero_shot" / f"{name}.csv"), keep_default_na=False)
    test = text_prompts_only(meta[meta["split"] == "test"])[["audio_id", "prompt_id"]]
    df = preds.merge(test, on="audio_id", how="inner")
    df = df.merge(data.load_speaker_metadata("ky"), on="speaker_id", how="left")
    print(f"{name}: {len(df)} text-prompt test clips scored; {len(preds) - len(df)} picture-prompt clips left out "
          f"(free descriptions, no fixed phrase)")

    rows = []
    for col, label in [("raw", "as output"), ("fluent", "repetitions removed first")]:
        ev = evaluate(df, texts, prompt_ids, canonical, col)
        row = {"model": name, "query": label, **summarise(ev)}
        rows.append(row)
        ev.drop(columns=["prediction_raw"]).to_csv(config.RESULTS_DIR / f"phrase_match_{name}_{col}.csv", index=False)
        print(f"\n== Query {label}\n" + "\n".join(f"  {k}: {v}" for k, v in row.items() if k not in {"model", "query"}))
        per_speaker = ev.groupby(["severity", "speaker_id"])["top1_ok"].mean()
        print("  top-1 by severity (speaker-averaged, 3 speakers each):",
              (per_speaker.groupby(level=0).mean() * 100).round(1).to_dict())
        print(f"  top-1 by speaker: min {per_speaker.min() * 100:.0f}%, max {per_speaker.max() * 100:.0f}%")
    summary_path = config.RESULTS_DIR / "phrase_match_summary.csv"
    new = pd.DataFrame(rows)
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        same = (old["model"] == name) & old["query"].isin(new["query"]) & (old["clips"] == len(df))
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(summary_path, index=False)
    print(f"\nSaved {summary_path}")


def data_path():
    from huggingface_hub import hf_hub_download

    return hf_hub_download(config.KY_REPO, "metadata.csv", repo_type="dataset")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    run(ap.parse_args().model)
