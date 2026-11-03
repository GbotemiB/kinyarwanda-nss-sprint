# CDLI-style scoring: Whisper BasicTextNormalizer, pooled WER and CER, per-utterance averaged WER
# (capped at 1.0; severity groups averaged per speaker first), loop count.
import jiwer
import pandas as pd
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

import models

_NORM = BasicTextNormalizer()


def normalise(text):
    return _NORM(str(text)).strip()


def prepare(df):
    """Add normalised columns and drop clips whose normalised reference is empty."""
    df = df.copy()
    df["ref_n"] = df["reference"].map(normalise)
    df["pred_n"] = df["prediction"].map(normalise)
    df["raw_n"] = df["prediction_raw"].map(normalise)
    df = df[df["ref_n"] != ""].copy()
    df["utt_wer"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df["ref_n"], df["pred_n"])]
    return df


def cer_nospace(refs, preds):
    """Pooled CER with all spaces removed, so word-splitting differences ("buri kwezi" vs "burikwezi") do not count."""
    return jiwer.cer([r.replace(" ", "") for r in refs], [p.replace(" ", "") for p in preds])


def score(df):
    """Summary numbers for a prepared frame. WER and CER are in percent."""
    refs = list(df["ref_n"])
    return {
        "utts": len(df),
        "WER": round(jiwer.wer(refs, list(df["pred_n"])) * 100, 1),
        "CER": round(jiwer.cer(refs, list(df["pred_n"])) * 100, 1),
        "CER_nospace": round(cer_nospace(refs, list(df["pred_n"])) * 100, 1),
        "utt_WER": round(df["utt_wer"].mean() * 100, 1),
        "raw_WER": round(jiwer.wer(refs, list(df["raw_n"])) * 100, 1),
        "raw_CER": round(jiwer.cer(refs, list(df["raw_n"])) * 100, 1),
        "loops": int(sum(models.looks_like_loop(t) for t in df["prediction_raw"])),
        "median_s_per_clip": round(df["seconds"].median(), 2),
    }


def by_severity(df):
    """Per-utterance WER by severity, averaged per speaker first (CDLI style). Needs a severity column."""
    per_speaker = df.groupby(["severity", "speaker_id"])["utt_wer"].mean()
    return (per_speaker.groupby(level=0).mean() * 100).round(1)


def by_prompt_type(df):
    """Pooled WER and CER per prompt type (text prompts are read sentences, picture prompts are free descriptions)."""
    rows = {}
    for kind, g in df.groupby("prompt_type"):
        refs = list(g["ref_n"])
        rows[kind] = {"utts": len(g), "WER": round(jiwer.wer(refs, list(g["pred_n"])) * 100, 1),
                      "CER": round(jiwer.cer(refs, list(g["pred_n"])) * 100, 1)}
    return pd.DataFrame(rows).T
