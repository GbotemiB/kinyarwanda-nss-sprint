# Beam search decoding of a NeMo CTC model with a KenLM word language model (pyctcdecode), and the dev-only search for its two weights.
# The model gives log probabilities for every frame. Greedy decoding takes the best token per frame. The beam search also scores the
# words with the language model: alpha is the weight of the language model, beta is a bonus per word (it stops the model from preferring
# fewer words). Pick alpha and beta on dev clips only, then score the test clips once (see notebooks/molab_lm_decode.py).
# The functions that need NeMo, pyctcdecode or KenLM import them inside the function, so the rest runs (and is tested) without them.
import collections

import jiwer
import numpy as np
import pandas as pd

import scoring
import zero_shot

UNK_LABEL = "<unk>"  # the unknown token of NeMo's sentencepiece models (pyctcdecode recognises this name itself)
UNK_LABELS = {UNK_LABEL, "[UNK]", "<UNK>"}  # unknown tokens of the NeMo and Hugging Face vocabularies; greedy decoding drops them
WORD_MARK = "▁"      # the sentencepiece mark for the start of a word


def grid_points(alphas, betas):
    """Every (alpha, beta) pair, alpha first."""
    return [(a, b) for a in alphas for b in betas]


def best_setting(rows):
    """The row with the lowest WER. On a tie the first row wins, so list the simpler settings first."""
    assert rows, "no settings were tried"
    return min(rows, key=lambda r: r["WER"])


def pieces_to_labels(pieces):
    """The label list pyctcdecode needs from the sentencepiece tokens of a NeMo CTC model: the tokens as they are (pyctcdecode turns
    "<unk>" into its own unknown token; renaming it first makes pyctcdecode miss it), and the blank (the last output) as the empty label."""
    return list(pieces) + [""]


def greedy_text(logprobs, labels):
    """Greedy CTC decoding: the best token per frame, repeats merged, blanks and unknown tokens dropped. The blank is the empty label
    (last for NeMo, first for w2v-BERT). Word starts are sentencepiece marks (NeMo) or spaces (w2v-BERT)."""
    blank = labels.index("")
    best = np.argmax(logprobs, axis=-1)
    kept = [int(t) for i, t in enumerate(best) if t != blank and (i == 0 or t != best[i - 1])]
    text = "".join("" if labels[t] in UNK_LABELS else labels[t] for t in kept).replace(WORD_MARK, " ")
    return " ".join(text.split())


def unigrams_from_corpus(path, min_count=1):
    """The words of a corpus file (one sentence per line) that occur at least min_count times, sorted. pyctcdecode needs the word list
    next to the KenLM file, to know which words are real."""
    counts = collections.Counter(word for line in open(path, encoding="utf-8") for word in line.split())
    return sorted(w for w, c in counts.items() if c >= min_count)


def pooled_wer(refs, hyps, normalise=None):
    """Pooled WER in percent with the CDLI-style normaliser (Kinyarwanda), or another normaliser (English: scoring.normalise, as the CDLI
    English card scores). Clips whose normalised reference is empty are dropped."""
    normalise = normalise or scoring.normalise_cdli
    pairs = [(normalise(r), normalise(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    return jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]) * 100


def tune(points, decode_fn, refs, normalise=None):
    """Try every (alpha, beta). decode_fn(alpha, beta) returns one text per reference. Returns one row per point with its pooled WER."""
    rows = []
    for alpha, beta in points:
        hyps = decode_fn(alpha, beta)
        assert len(hyps) == len(refs), "decode_fn must return one text per clip"
        rows.append({"alpha": alpha, "beta": beta, "WER": round(pooled_wer(refs, hyps, normalise), 2)})
    return rows


def result_frame(metas, texts, seconds=0.0):
    """Per-clip rows in the layout of the other result CSVs (see zero_shot.ROW_COLUMNS), so compare_runs.py can read them.
    `seconds` is the time per clip."""
    assert len(metas) == len(texts), "one text per clip"
    return pd.DataFrame([zero_shot.make_row(m, t, t, False, seconds) for m, t in zip(metas, texts)], columns=zero_shot.ROW_COLUMNS)


def model_labels(model, n_outputs):
    """The label list for pyctcdecode from a loaded NeMo BPE model. n_outputs is the model's output size (tokens plus the blank)."""
    tokenizer = model.tokenizer
    try:
        pieces = [tokenizer.ids_to_tokens([i])[0] for i in range(n_outputs - 1)]
    except AttributeError:  # a tokenizer wrapper without ids_to_tokens: ask the sentencepiece processor directly
        pieces = [tokenizer.tokenizer.id_to_piece(i) for i in range(n_outputs - 1)]
    return pieces_to_labels(pieces)


def w2v_labels(vocab, pad_token, word_delimiter="|"):
    """The label list pyctcdecode needs from a Hugging Face CTC tokenizer vocabulary ({token: id}): in id order, the padding token
    (the CTC blank) as the empty label and the word delimiter as a space."""
    assert sorted(vocab.values()) == list(range(len(vocab))), "vocabulary ids must be 0 to n-1"
    labels = [""] * len(vocab)
    for token, i in vocab.items():
        labels[i] = "" if token == pad_token else " " if token == word_delimiter else token
    assert labels.count("") == 1, "exactly one blank (the padding token) is needed"
    return labels


def hf_logprobs(model, processor, arrays):
    """Log probabilities (frames x outputs, float32 numpy) of a Hugging Face CTC model, one clip at a time on the model's device."""
    import torch

    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for audio in arrays:
            features = processor(np.asarray(audio, dtype=np.float32), sampling_rate=16000, return_tensors="pt").to(device)
            logits = model(**features).logits[0].float()
            out.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
    return out


def get_logprobs(model, arrays):
    """Log probabilities (frames x outputs, float32 numpy) for each clip, one clip at a time on the model's device."""
    import torch

    device = next(model.parameters()).device
    out = []
    model.eval()
    with torch.no_grad():
        for audio in arrays:
            signal = torch.tensor(np.asarray(audio, dtype=np.float32), device=device).unsqueeze(0)
            length = torch.tensor([signal.shape[1]], device=device)
            log_probs = model.forward(input_signal=signal, input_signal_length=length)[0]
            out.append(log_probs[0].float().cpu().numpy())
    return out


def build_decoder(labels, lm_path=None, unigrams=None, alpha=0.5, beta=1.0):
    """A pyctcdecode decoder. Without lm_path it is a plain beam search with no language model."""
    from pyctcdecode import build_ctcdecoder

    if lm_path is None:
        return build_ctcdecoder(labels)
    return build_ctcdecoder(labels, kenlm_model_path=str(lm_path), unigrams=unigrams, alpha=alpha, beta=beta)


def decode_batch(decoder, logprobs, beam_width=100, processes=16):
    """Decode all clips with a pool of worker processes. The pool is made after the decoder, so the workers inherit it."""
    import multiprocessing

    with multiprocessing.get_context("fork").Pool(processes) as pool:
        return [t.strip() for t in decoder.decode_batch(pool, logprobs, beam_width=beam_width)]
