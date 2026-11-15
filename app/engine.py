# The app's recognition logic, without the web layer (app/server.py), so it can be tested on its own.
# One ONNX CTC model per language (src/models.py registry names), greedy decoding with a confidence per word, stutter repetitions
# removed for the fluent text (src/phrase_match.fluent), and phrase mode: the closest phrases of a phrase list by edit distance.
# Nothing is saved: audio and text live only for the request.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import lm_decode  # noqa: E402
import models  # noqa: E402
import phrase_match  # noqa: E402

SR = 16000
# The models trained with noise augmentation (much better in noisy rooms, no loss on clean speech; CLAUDE.md section 15).
DEFAULT_MODELS = {"ky": "nemo-ky-10ep-noise-int8", "en": "fastconformer-en-10ep-noise-int8"}
PHRASE_FILES = {"everyday": ROOT / "app" / "phrases" / "{language}_everyday.csv",
                "cdli": ROOT / "data" / "phrases" / "{language}_cdli.csv"}  # private (dataset transcripts): only on machines that built it


def available_groups(languages=("ky", "en")):
    """The phrase groups that have a file for at least one language, in PHRASE_FILES order. On a public server the private
    "cdli" group is missing, so the page does not offer it."""
    return [g for g, path in PHRASE_FILES.items() if any(Path(str(path).format(language=lang)).exists() for lang in languages)]


def words_with_confidence(logprobs, labels):
    """Greedy CTC decoding that also returns, for each word, its lowest token probability (0 to 1). A low value marks a word the
    model was unsure of. Same text as lm_decode.greedy_text."""
    blank = labels.index("")
    best = np.argmax(logprobs, axis=-1)
    words = [["", 1.0]]  # [text, lowest probability]; a space in a piece starts a new word
    for i, t in enumerate(best):
        if t == blank or (i > 0 and t == best[i - 1]) or labels[t] in lm_decode.UNK_LABELS:
            continue
        prob = float(np.exp(logprobs[i, t]))
        for j, part in enumerate(labels[t].replace(lm_decode.WORD_MARK, " ").split(" ")):
            if j > 0:
                words.append(["", 1.0])
            if part:
                words[-1][0] += part
                words[-1][1] = min(words[-1][1], prob)
    return [{"word": w, "confidence": round(c, 3)} for w, c in words if w]


def to_mono_16k(audio, sr):
    """Mono float32 at 16 kHz (linear interpolation; the browser already sends 16 kHz, this only guards other rates)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SR and len(audio):
        n = int(round(len(audio) * SR / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


class PhraseList:
    """The phrases of one language and group, normalised once like the queries."""

    def __init__(self, frame):
        frame = frame.fillna("")
        self.phrases, self.meanings = list(frame["phrase"]), list(frame["meaning"])
        self.norm = [phrase_match.fluent_norm(p) for p in self.phrases]

    @classmethod
    def load(cls, language, groups):
        frames = []
        for group in groups:
            path = Path(str(PHRASE_FILES[group]).format(language=language))
            if path.exists():
                frames.append(pd.read_csv(path))
        return cls(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["phrase", "meaning"]))

    def closest(self, text, k=3):
        """The k closest phrases to a transcript (stutter repetitions removed first), with their similarity (0 to 1)."""
        query = phrase_match.fluent_norm(text)
        if not query or not self.phrases:
            return []
        scored = sorted(((Levenshtein.normalized_similarity(query, n), i) for i, n in enumerate(self.norm)), reverse=True)[:k]
        return [{"phrase": self.phrases[i], "meaning": self.meanings[i], "similarity": round(s, 3)} for s, i in scored]


class Engine:
    """Loads each language's model once (on first use) and recognises one recording at a time."""

    def __init__(self, model_names=None, threads=4):
        self.model_names = {**DEFAULT_MODELS, **(model_names or {})}
        self.threads, self._models, self._phrases = threads, {}, {}

    def model(self, language):
        if language not in self._models:
            self._models[language] = models.load_model(self.model_names[language], num_threads=self.threads, device="cpu")
        return self._models[language]

    def phrases(self, language, groups):
        key = (language, tuple(sorted(groups)))
        if key not in self._phrases:
            self._phrases[key] = PhraseList.load(language, groups)
        return self._phrases[key]

    def recognise(self, audio, sr, language, groups=("everyday",), k=3):
        """Verbatim text, fluent text (repetitions removed), words with confidence, and the k closest phrases."""
        model = self.model(language)
        words = words_with_confidence(model.logprobs(to_mono_16k(audio, sr)), model.labels)
        verbatim = " ".join(w["word"] for w in words)
        return {"verbatim": verbatim, "fluent": phrase_match.fluent(verbatim), "words": words,
                "phrases": self.phrases(language, groups).closest(verbatim, k)}
