# CPU speed and memory of the final system: the fine-tuned NeMo CTC model plus the KenLM beam search (pyctcdecode, one process).
# Same clips and same table as src/cpu_benchmark.py (data/sample/ky, results/cpu_benchmark.csv), so the rows compare with the others.
# Each clip is timed in two parts: the model (log probabilities, uses `threads` CPU threads) and the beam search (pure Python, one core).
# Each thread count runs in its own process, because peak memory is a per-process maximum.
# Needs NeMo, pyctcdecode and the kenlm Python module (Linux, see notebooks/molab_lm_cpu.py).
# Usage: python src/lm_cpu_benchmark.py --weights best.nemo --lm mix_5gram.bin --unigrams unigrams.txt --label nemo-ctc-lr1e-4+lm-mix
import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import soundfile as sf

import cpu_benchmark
import lm_decode
from make_sample import sample_dir
from smoke_models import peak_rss_gb


def make_row(label, threads, audio_s, load_s, model_mb, model_s, decode_s, cpu):
    """One row for results/cpu_benchmark.csv. The time per clip is model plus beam search. The beam-search share is printed, not stored."""
    total = [m + d for m, d in zip(model_s, decode_s)]
    return {"model": label, "threads": threads, "clips": len(total), "audio_s": round(sum(audio_s), 1), "load_s": round(load_s, 1),
            "model_mb": model_mb, **cpu_benchmark.summarise(total, audio_s), "peak_rss_gb": round(peak_rss_gb(), 2), "cpu": cpu,
            "cpu_busy_pct": cpu_benchmark.cpu_busy_pct(0.5)}  # measured after the run here


def run_one(a, threads):
    import models

    directory = sample_dir("ky")
    files = list(pd.read_csv(directory / "sample.csv")["file"])[:a.clips]
    arrays = [sf.read(directory / f, dtype="float32")[0] for f in files]
    audio_s = [len(x) / 16000 for x in arrays]

    t0 = time.time()
    nemo = models.NemoCtc({"repo": a.weights}, threads, "cpu")
    first = lm_decode.get_logprobs(nemo.model, arrays[:1])[0]  # also the warm-up of the model
    labels = lm_decode.model_labels(nemo.model, first.shape[1])
    unigrams = [w.strip() for w in open(a.unigrams, encoding="utf-8") if w.strip()]
    decoder = lm_decode.build_decoder(labels, a.lm, unigrams, a.alpha, a.beta)
    decoder.decode(first, beam_width=a.beam)  # warm-up of the beam search
    load_s = time.time() - t0

    model_s, decode_s = [], []
    for audio in arrays:
        t0 = time.time()
        lp = lm_decode.get_logprobs(nemo.model, [audio])[0]
        t1 = time.time()
        decoder.decode(lp, beam_width=a.beam)
        model_s.append(t1 - t0)
        decode_s.append(time.time() - t1)
    model_mb = nemo.size_mb() + round(Path(a.lm).stat().st_size / 1e6)
    row = make_row(a.label, threads, audio_s, load_s, model_mb, model_s, decode_s, cpu_benchmark.cpu_name())
    cpu_benchmark.append_row(cpu_benchmark.OUT_CSV, row)
    print(row)
    print(f"  median per clip: model {statistics.median(model_s):.3f} s, beam search {statistics.median(decode_s):.3f} s "
          f"(model weights {nemo.size_mb()} MB, language model {model_mb - nemo.size_mb()} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="the fine-tuned .nemo file")
    ap.add_argument("--lm", required=True, help="the KenLM binary (for example mix_5gram.bin)")
    ap.add_argument("--unigrams", required=True, help="text file with the language model's words, one per line")
    ap.add_argument("--label", required=True, help="name for the CSV row")
    ap.add_argument("--alpha", type=float, default=0.3, help="language model weight (chosen on dev)")
    ap.add_argument("--beta", type=float, default=0.0, help="word bonus (chosen on dev)")
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--threads", type=int, nargs="+", default=[os.cpu_count(), 2])
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)  # internal: run a single thread count in this process
    a = ap.parse_args()
    if a.one:
        run_one(a, a.threads[0])
    else:
        for n in a.threads:
            subprocess.run([sys.executable, __file__, "--weights", a.weights, "--lm", a.lm, "--unigrams", a.unigrams, "--label", a.label,
                            "--alpha", str(a.alpha), "--beta", str(a.beta), "--beam", str(a.beam), "--clips", str(a.clips),
                            "--threads", str(n), "--one"], check=True)
