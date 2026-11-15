# Language model decoding of a fine-tuned CTC model (NeMo, or w2v-BERT with --kind w2vbert) as one command, for any language, so it
# can run as a background job. For each KenLM model, alpha (language model weight) and beta (bonus per word) are chosen on DEV clips of one
# prompt type only (picture prompts by default: the text-prompt sentences are in the train transcripts, so the mix model would look better
# there for the wrong reason). The choice is saved, then the TEST clips are decoded once with it.
# Two checks first: greedy decoding of the log probabilities must give the saved greedy text of the same model (results/zero_shot*/<base>.csv),
# and beam search without a language model is compared with greedy (word splits at subword boundaries are reported).
# Needs NeMo, pyctcdecode and the kenlm Python module (Linux; molab). Never reads `extra`.
# Usage: python src/lm_decode_run.py --language en --weights best.nemo --base fastconformer-ctc-en-ft \
#            --lm cv=cv_5gram.bin --lm mix=mix_5gram.bin --corpus cv=corpus_cv.txt --corpus mix=corpus_mix_w20.txt
#        w2v-BERT: --kind w2vbert --weights <folder with the best checkpoint (config.json, model.safetensors, processor files)>
#        Quick check: add --n 20 --alphas 0.5 --betas 1.0 (results are labelled -smoke and do not enter the summary table)
import argparse
import json
import time

import pandas as pd

import config
import lm_decode
import results_store
import scoring
import zero_shot


def parse_pairs(items):
    """["cv=a.bin", "mix=b.bin"] -> {"cv": "a.bin", "mix": "b.bin"}."""
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        assert sep and name and path, f"expected name=path, got {item!r}"
        assert name not in out, f"{name} given twice"
        out[name] = path
    return out


def normaliser(language):
    """The normaliser of the CDLI model card of the language: CDLI-style (apostrophe step) for Kinyarwanda, plain for English."""
    return scoring.normalise_cdli if language == "ky" else scoring.normalise


def tune_indices(metas, tune_on):
    """Positions of the dev clips used to choose alpha and beta."""
    idx = [i for i, m in enumerate(metas) if m["prompt_type"] == tune_on]
    assert idx, f"no dev clips of type {tune_on!r}"
    return idx


def result_label(base, lm_name, smoke):
    return f"{base}-lm-{lm_name}" + ("-smoke" if smoke else "")


def model_logprobs(kind, weights, arrays_by_split):
    """Log probabilities per split and the label list for pyctcdecode, for a NeMo or a w2v-BERT CTC model (on the GPU)."""
    import models

    if kind == "nemo":
        model = models.NemoCtc({"repo": weights}, 4, "cuda")
        logprobs = {split: lm_decode.get_logprobs(model.model, arrays) for split, arrays in arrays_by_split.items()}
        labels = lm_decode.model_labels(model.model, next(iter(logprobs.values()))[0].shape[1])
    else:
        model = models.HfW2vBert({"repo": weights}, 4, "cuda")
        logprobs = {split: lm_decode.hf_logprobs(model.model, model.processor, arrays) for split, arrays in arrays_by_split.items()}
        tokenizer = model.processor.tokenizer
        labels = lm_decode.w2v_labels(tokenizer.get_vocab(), tokenizer.pad_token)
    assert len(labels) == next(iter(logprobs.values()))[0].shape[1], "labels and model output do not match"
    return logprobs, labels


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", choices=["ky", "en"], required=True)
    ap.add_argument("--kind", choices=["nemo", "w2vbert"], default="nemo")
    ap.add_argument("--weights", required=True, help="the fine-tuned .nemo file (nemo) or checkpoint folder (w2vbert)")
    ap.add_argument("--base", required=True, help="registry name of the model; its greedy test CSV is results/zero_shot*/<base>.csv")
    ap.add_argument("--lm", action="append", required=True, help="name=path of a KenLM binary (repeat for several)")
    ap.add_argument("--corpus", action="append", required=True, help="name=path of the corpus of each language model (its word list)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[-1.0, 0.0, 1.0, 2.0])
    ap.add_argument("--tune_on", default="picture prompt")
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--n", type=int, default=None, help="clips per split (quick check); default all")
    a = ap.parse_args(argv)
    a.lm, a.corpus = parse_pairs(a.lm), parse_pairs(a.corpus)
    assert set(a.lm) == set(a.corpus), "every language model needs its corpus"
    return a


def main(a):
    import data

    config.hf_login()
    norm, smoke = normaliser(a.language), a.n is not None
    out_dir, summary_csv = zero_shot.output_paths(a.language)
    work_dir = config.RESULTS_DIR / f"lm_decode_{a.language}"
    work_dir.mkdir(parents=True, exist_ok=True)

    clips = {}
    for split in ("validation", "test"):
        pairs = list(data.iter_audio(a.language, data.select_clips(a.language, a.n, split), split))
        clips[split] = ([m for m, _ in pairs], [x for _, x in pairs])
        print(f"{split}: {len(pairs)} clips", flush=True)
    logprobs, labels = model_logprobs(a.kind, a.weights, {split: arrays for split, (_, arrays) in clips.items()})
    greedy = {split: [lm_decode.greedy_text(lp, labels) for lp in logprobs[split]] for split in logprobs}

    # Check 1: the label order is right if our greedy text matches the saved greedy run of the same weights.
    saved = pd.read_csv(results_store.local_csv(out_dir / f"{a.base}.csv"), keep_default_na=False).set_index("audio_id")
    gap = lm_decode.pooled_wer([saved.loc[m["audio_id"], "prediction_raw"] for m in clips["test"][0]], greedy["test"], norm)
    print(f"check 1: greedy text against the saved greedy run, WER between them {gap:.2f}% on {len(greedy['test'])} test clips", flush=True)
    assert gap < 2.0, "the greedy text differs from the saved run: the label list is probably wrong"
    # Check 2: beam search without a language model, against greedy (pyctcdecode can split words at subword boundaries).
    dev_refs = [m["transcription"] for m in clips["validation"][0]]
    plain = lm_decode.decode_batch(lm_decode.build_decoder(labels), logprobs["validation"], a.beam, a.processes)
    print(f"check 2: dev without a language model, beam {lm_decode.pooled_wer(dev_refs, plain, norm):.1f}% "
          f"against greedy {lm_decode.pooled_wer(dev_refs, greedy['validation'], norm):.1f}%", flush=True)

    # Dev only: choose alpha and beta per language model, and save the choice before any test clip is decoded.
    idx = tune_indices(clips["validation"][0], a.tune_on)
    refs, lps = [dev_refs[i] for i in idx], [logprobs["validation"][i] for i in idx]
    greedy_tune = lm_decode.pooled_wer(refs, [greedy["validation"][i] for i in idx], norm)
    print(f"tuning on {len(idx)} dev clips of type {a.tune_on!r}; greedy WER on them {greedy_tune:.1f}%", flush=True)
    chosen, unigrams = {}, {}
    for name in a.lm:
        unigrams[name] = lm_decode.unigrams_from_corpus(a.corpus[name])

        def decode(alpha, beta, name=name):
            t0 = time.time()
            texts = lm_decode.decode_batch(lm_decode.build_decoder(labels, a.lm[name], unigrams[name], alpha, beta), lps, a.beam, a.processes)
            print(f"  [{name}] alpha {alpha}, beta {beta}: {time.time() - t0:.0f} s", flush=True)
            return texts

        table = pd.DataFrame(lm_decode.tune(lm_decode.grid_points(a.alphas, a.betas), decode, refs, norm))
        table.to_csv(work_dir / f"tuning_{result_label(a.base, name, smoke)}.csv", index=False)
        chosen[name] = lm_decode.best_setting(table.to_dict("records"))
        print(f"[{name}] dev WER by alpha (rows) and beta (columns):\n{table.pivot(index='alpha', columns='beta', values='WER').to_string()}")
        print(f"[{name}] chosen {chosen[name]} | greedy on the same clips {greedy_tune:.1f}%", flush=True)
    (work_dir / f"chosen_{a.base}{'-smoke' if smoke else ''}.json").write_text(json.dumps(
        {"tune_on": a.tune_on, "beam": a.beam, "greedy_dev_tune_WER": greedy_tune, "chosen": chosen}, indent=1))

    # Test, once per language model with the dev choice. Same per-clip layout and summary table as every other model.
    metas = clips["test"][0]
    speakers = data.load_speaker_metadata(a.language)
    for name, setting in chosen.items():
        t0 = time.time()
        texts = lm_decode.decode_batch(lm_decode.build_decoder(labels, a.lm[name], unigrams[name], setting["alpha"], setting["beta"]),
                                       logprobs["test"], a.beam, a.processes)
        label = result_label(a.base, name, smoke)
        frame = lm_decode.result_frame(metas, texts, (time.time() - t0) / len(texts))
        frame.to_csv((out_dir if not smoke else work_dir) / f"{label}.csv", index=False)
        scored = scoring.prepare(frame).merge(speakers, on="speaker_id", how="left")
        summary = zero_shot.make_summary(label, scored, scoring.by_prompt_type(scored), "cpu", None, "test")
        if not smoke:
            zero_shot.update_summary(summary_csv, summary)
        print(f"\n[{name}] TEST alpha {setting['alpha']} beta {setting['beta']}: " +
              ", ".join(f"{k} {summary[k]}" for k in ("WER", "CER", "utt_WER", "utt_CER", "text_prompt_WER", "picture_prompt_WER")), flush=True)
    greedy_scored = scoring.score(scoring.prepare(lm_decode.result_frame(metas, greedy["test"])))
    print(f"[greedy] TEST: WER {greedy_scored['WER']}, CER {greedy_scored['CER']}, utt_WER {greedy_scored['utt_WER']}", flush=True)


if __name__ == "__main__":
    main(parse_args())
