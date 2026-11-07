# CDLI-style scoring: Whisper BasicTextNormalizer, pooled WER and CER, per-utterance averaged WER and CER
# (capped at 1.0; severity groups averaged per speaker first), loop count.
# Two normalisers: `normalise` (Whisper BasicTextNormalizer only, the columns without a suffix) and
# `normalise_cdli` (the CDLI model-card version with the Kinyarwanda apostrophe step, columns ending in _cdli).
import re

import jiwer
import pandas as pd
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

import models

_NORM = BasicTextNormalizer()


_APOSTROPHE_GLYPHS = re.compile("[\u2019\u2018\u02bc`\u00b4]")


def normalise(text):
    return _NORM(str(text)).strip()


def normalise_cdli(text):
    """The normaliser in the CDLI model cards: apostrophe glyphs are unified, then the elision apostrophe is
    removed and the tokens joined (n'abantu -> nabantu), then Whisper's BasicTextNormalizer."""
    return _NORM(_APOSTROPHE_GLYPHS.sub("'", str(text)).replace("'", "")).strip()


def prepare(df):
    """Add normalised columns and drop clips whose normalised reference is empty."""
    df = df.copy()
    df["ref_n"] = df["reference"].map(normalise)
    df["pred_n"] = df["prediction"].map(normalise)
    df["raw_n"] = df["prediction_raw"].map(normalise)
    df = df[df["ref_n"] != ""].copy()
    df["utt_wer"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df["ref_n"], df["pred_n"])]
    df["raw_utt_wer"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df["ref_n"], df["raw_n"])]
    df["utt_cer"] = [min(1.0, jiwer.cer(r, p)) for r, p in zip(df["ref_n"], df["pred_n"])]  # capped like the WER
    df["ref_c"] = df["reference"].map(normalise_cdli)
    df["pred_c"] = df["prediction"].map(normalise_cdli)
    df["raw_c"] = df["prediction_raw"].map(normalise_cdli)
    df["utt_wer_c"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df["ref_c"], df["pred_c"])]
    df["raw_utt_wer_c"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df["ref_c"], df["raw_c"])]
    df["utt_cer_c"] = [min(1.0, jiwer.cer(r, p)) for r, p in zip(df["ref_c"], df["pred_c"])]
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
        "utt_CER": round(df["utt_cer"].mean() * 100, 1),
        "raw_WER": round(jiwer.wer(refs, list(df["raw_n"])) * 100, 1),
        "raw_CER": round(jiwer.cer(refs, list(df["raw_n"])) * 100, 1),
        # Plain greedy text, plain normaliser: the CDLI English model cards score this way (no apostrophe step).
        "raw_utt_WER": round(df["raw_utt_wer"].mean() * 100, 1),
        "loops": int(sum(models.looks_like_loop(t) for t in df["prediction_raw"])),
        "median_s_per_clip": round(df["seconds"].median(), 2),
        # CDLI model-card scoring. raw_ is the plain greedy text, which is what CDLI's numbers are based on.
        "WER_cdli": round(jiwer.wer(list(df["ref_c"]), list(df["pred_c"])) * 100, 1),
        "CER_cdli": round(jiwer.cer(list(df["ref_c"]), list(df["pred_c"])) * 100, 1),
        "utt_WER_cdli": round(df["utt_wer_c"].mean() * 100, 1),
        "utt_CER_cdli": round(df["utt_cer_c"].mean() * 100, 1),
        "raw_WER_cdli": round(jiwer.wer(list(df["ref_c"]), list(df["raw_c"])) * 100, 1),
        "raw_utt_WER_cdli": round(df["raw_utt_wer_c"].mean() * 100, 1),
    }


def by_severity(df, column="utt_wer"):
    """Per-utterance WER (or CER) by severity, averaged per speaker first (CDLI style). Needs a severity column.
    column: utt_wer (our normaliser), utt_wer_c or raw_utt_wer_c (CDLI-style normaliser), utt_cer or utt_cer_c for CER."""
    per_speaker = df.groupby(["severity", "speaker_id"])[column].mean()
    return (per_speaker.groupby(level=0).mean() * 100).round(1)


def by_prompt_type(df):
    """Pooled WER and CER per prompt type (text prompts are read sentences, picture prompts are free descriptions)."""
    rows = {}
    for kind, g in df.groupby("prompt_type"):
        refs = list(g["ref_n"])
        rows[kind] = {"utts": len(g), "WER": round(jiwer.wer(refs, list(g["pred_n"])) * 100, 1),
                      "CER": round(jiwer.cer(refs, list(g["pred_n"])) * 100, 1)}
    return pd.DataFrame(rows).T
