# Writes tests/fixtures/web_engine_cases.json: inputs and the outputs of the PYTHON functions that web/lib/engine.js ports.
# tests/web/engine.test.mjs runs the JavaScript on the same inputs and expects the same outputs.
# Inputs are synthetic or from the public everyday phrase lists (app/phrases/); no CDLI transcripts.
# Usage: pixi run python tests/web/make_engine_fixtures.py   (re-run after changing any of the Python functions)
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import engine  # noqa: E402
import phrase_match  # noqa: E402
import scoring  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "web_engine_cases.json"
LABEL_REPOS = {"ky": "oluwagbotty/nemo-ctc-ky-ft-10ep-noise-onnx", "en": "oluwagbotty/fastconformer-ctc-en-ft-10ep-noise-onnx"}
LOW = -50.0  # every token that is not the chosen one gets this log probability

HAND_TEXTS = [
    "", "   ", "Muraho.", "Amakuru ?", "mu mu mu gihe", "nyo nyohereza", "mu muhanda", "i i ishuri", "ku ku ku kwa",
    "n'abantu", "n’abantu", "NʼABANTU", "ndashaka [noise] amazi", "ndashaka <unk> amazi", "ndashaka (inaudible) amazi",
    "Hello, how are you?", "It's 5 o'clock!", "café naïve résumé", "ＡＢＣ full width",
    "tab\tand\nnewline", "emoji \U0001f600 here", "under_score and 123 numbers", "İstanbul", "straße",
    "wa wa wa wa", "ba ba babyeyi", "a a amazi", "ndi ndi ndi ndishaka", "uyu uyu munsi", "ni ni nijoro", "kwa kwa kwa muganga",
    "bi bi bi bi bitatu", "mwa mwaramutse mwaramutse", "« guillemets » and — dashes", "a.b.c", "$100 + 5% = ?",
]


def random_texts(rng, phrases, n=150):
    pool = list("abcdefghijklmnopqrstuvwxyz      ''’.,?!-()[]<>éàü0123456789_")
    texts = []
    for _ in range(n // 2):
        texts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))
    for _ in range(n // 2):  # stutter-like text built from real phrase words
        w = rng.choice(phrases).split()
        out = []
        for word in w:
            for _ in range(rng.choice([0, 0, 1, 2, 3])):
                out.append(word[: rng.randint(1, max(1, len(word)))])
            out.append(word)
        texts.append(" ".join(out))
    return texts


def logprob_case(rng, labels, frames):
    """A sparse frame list [(token, logprob)] and the dense matrix it stands for."""
    vocab = len(labels)
    blank = labels.index("")
    mark = [i for i, label in enumerate(labels) if label.startswith(engine.lm_decode.WORD_MARK)]
    unk = [i for i, label in enumerate(labels) if label in engine.lm_decode.UNK_LABELS]
    seq, prev = [], blank
    for _ in range(frames):
        r = rng.random()
        if r < 0.4:
            tok = blank
        elif r < 0.55:
            tok = prev  # a repeat
        elif r < 0.75 and mark:
            tok = rng.choice(mark)
        elif r < 0.77 and unk:
            tok = rng.choice(unk)
        else:
            tok = rng.randrange(vocab)
        value = float(np.float32(np.log(rng.uniform(0.05, 1.0))))
        seq.append([tok, value])
        prev = tok
    dense = np.full((frames, vocab), LOW, dtype=np.float32)
    for t, (tok, value) in enumerate(seq):
        dense[t, tok] = value
    return seq, dense


def mutate(rng, text):
    chars = list(text.lower())
    for _ in range(rng.randint(0, 4)):
        if not chars:
            break
        i = rng.randrange(len(chars))
        op = rng.choice(["drop", "swap", "dup"])
        if op == "drop":
            chars.pop(i)
        elif op == "swap":
            chars[i] = rng.choice("abcdefghijklmnopqrstuvwxyz ")
        else:
            chars.insert(i, chars[i])
    return "".join(chars)


def main():
    rng = random.Random(0)
    lists = {lang: pd.read_csv(ROOT / "app" / "phrases" / f"{lang}_everyday.csv") for lang in ("ky", "en")}
    all_phrases = [p for frame in lists.values() for p in frame["phrase"]]
    texts = HAND_TEXTS + random_texts(rng, all_phrases) + all_phrases
    text_cases = [{"text": t, "normalise": scoring.normalise(t), "words": phrase_match._words(t), "fluent": phrase_match.fluent(t),
                   "fluent_norm": phrase_match.fluent_norm(t)} for t in texts]

    labels = {lang: json.loads(Path(hf_hub_download(repo, "labels.json")).read_text(encoding="utf-8")) for lang, repo in LABEL_REPOS.items()}
    decode_cases = []
    for lang in ("ky", "en"):
        for frames in [1, 2, 5, 20, 60, 150]:
            for _ in range(3):
                seq, dense = logprob_case(rng, labels[lang], frames)
                decode_cases.append({"language": lang, "frames": seq, "words": engine.words_with_confidence(dense, labels[lang]),
                                     "greedy_text": engine.lm_decode.greedy_text(dense, labels[lang])})

    phrase_cases = []
    for lang, frame in lists.items():
        plist = engine.PhraseList(frame)
        queries = ["", "zzzz", "a"] + [mutate(rng, p) for p in rng.sample(list(frame["phrase"]), 40)]
        queries += [" ".join(rng.choice(list(frame["phrase"])).split()[:1] * 3) for _ in range(10)]  # stutter-like queries
        for q in queries:
            for k in (1, 3, 5):
                phrase_cases.append({"language": lang, "query": q, "k": k, "closest": plist.closest(q, k)})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"low": LOW, "labels": labels, "text": text_cases, "decode": decode_cases, "phrases": phrase_cases},
                              ensure_ascii=False, indent=None))
    print(f"wrote {OUT}: {len(text_cases)} text, {len(decode_cases)} decode, {len(phrase_cases)} phrase cases, "
          f"{OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
