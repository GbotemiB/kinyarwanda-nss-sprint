# Smoke test one registry model on a few clips from the sample (run make_sample.py first).
# Reports load time, peak memory, seconds per clip and the text. No metrics are computed.
# Usage: pixi run python src/smoke_models.py <model name> [ky|en] [n clips] [threads] [device]
import resource
import sys
import time

import pandas as pd
import soundfile as sf

import models
from make_sample import sample_dir


def peak_rss_gb():
    """Peak memory of this process in GB (macOS reports bytes, Linux reports KB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e9 if sys.platform == "darwin" else peak / 1e6


def run_clips(model, arrays):
    """Transcribe each clip on its own. Return a list of (text, seconds)."""
    results = []
    for a in arrays:
        t0 = time.time()
        text = model.transcribe([a])[0]
        results.append((text, time.time() - t0))
    return results


def main(name, language, n_clips, threads, device=None):
    directory = sample_dir(language)
    df = pd.read_csv(directory / "sample.csv").head(n_clips)
    arrays = [sf.read(directory / f, dtype="float32")[0] for f in df["file"]]

    t0 = time.time()
    model = models.load_model(name, num_threads=threads, device=device)
    print(f"{name}: loaded in {time.time() - t0:.1f} s, {threads} threads, device {device or 'default'}")

    results = run_clips(model, arrays)
    for (_, row), (text, secs) in zip(df.iterrows(), results):
        print(f"\n{row['file']} ({row['audio_length']:.1f} s audio, {secs:.2f} s to decode)")
        print(f"  reference: {row['reference']}")
        print(f"  {name}: {text}")
    mean = sum(s for _, s in results) / len(results)
    print(f"\nMean {mean:.2f} s per clip | peak memory {peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1] if len(a) > 1 else "ky", int(a[2]) if len(a) > 2 else 3, int(a[3]) if len(a) > 3 else 4,
         a[4] if len(a) > 4 else None)
