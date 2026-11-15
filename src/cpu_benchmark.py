# CPU speed and memory benchmark for the cost table. Uses the clips in data/sample/ky (run make_sample.py first).
# Each thread count runs in its own process, because peak memory is a per-process maximum.
# The Mac is faster than budget hardware, so also run with few threads (2) to get closer to a low-cost device.
# Usage: pixi run python src/cpu_benchmark.py <model name> [--threads 10 2] [--clips 10] [--language en]  (en: clips in data/sample/en)
#        Weights of a variant run: add --weights <path or Hugging Face name> --label <name for the CSV row>
import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import soundfile as sf

import config
import models
from make_sample import sample_dir
from smoke_models import peak_rss_gb, run_clips

OUT_CSV = config.RESULTS_DIR / "cpu_benchmark.csv"
COLUMNS = ["model", "threads", "clips", "audio_s", "load_s", "model_mb", "median_s_per_clip", "mean_s_per_clip", "max_s_per_clip",
           "real_time_factor", "peak_rss_gb", "cpu", "cpu_busy_pct"]  # max: the slowest clip (a Whisper loop can take many times the median)
# cpu_busy_pct: share of all CPU cores in use by other programs over 2 s just before timing (the load average is misleading on macOS,
# it also counts threads waiting for disk or network); a quiet Mac is below about 10%


def summarise(seconds, audio_seconds):
    """Median, mean and slowest seconds per clip, and the real-time factor (decode time / audio time, below 1 is faster than real time)."""
    return {"median_s_per_clip": round(statistics.median(seconds), 3),
            "mean_s_per_clip": round(statistics.mean(seconds), 3),
            "max_s_per_clip": round(max(seconds), 3),
            "real_time_factor": round(sum(seconds) / sum(audio_seconds), 3)}


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        with open("/proc/cpuinfo") as f:  # Linux and WSL2
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))


def cpu_busy_pct(seconds=2):
    """Percent of all CPU cores in use over a short window (empty if psutil is missing)."""
    try:
        import psutil
    except ImportError:
        return ""
    return round(psutil.cpu_percent(interval=seconds), 1)


def model_size_mb(model):
    """Saved weight size in MB, for models that can report it (PyTorch ones). Empty for the ONNX models."""
    return round(model.size_mb()) if hasattr(model, "size_mb") else ""


def append_row(path, row):
    """Add a row to the CSV. The file is rewritten, so rows written before a column was added keep their values (empty new column)."""
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).reindex(columns=COLUMNS).to_csv(path, index=False)


def run_one(name, threads, n_clips, weights=None, label=None, language="ky", out=None):
    directory = sample_dir(language)
    files = list(pd.read_csv(directory / "sample.csv")["file"])[:n_clips]
    arrays = [sf.read(directory / f, dtype="float32")[0] for f in files]
    audio_s = [len(a) / 16000 for a in arrays]

    t0 = time.time()
    model = models.load_model(name, num_threads=threads, device="cpu", repo=weights)
    load_s = time.time() - t0
    model.transcribe([arrays[0]])  # warm-up, not timed
    busy = cpu_busy_pct()
    seconds = [s for _, s in run_clips(model, arrays)]

    row = {"model": label or name, "threads": threads, "clips": len(arrays), "audio_s": round(sum(audio_s), 1),
           "load_s": round(load_s, 1), "model_mb": model_size_mb(model), **summarise(seconds, audio_s), "peak_rss_gb": round(peak_rss_gb(), 2),
           "cpu": cpu_name(), "cpu_busy_pct": busy}
    append_row(out or OUT_CSV, row)
    print(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(models.MODELS))
    ap.add_argument("--threads", type=int, nargs="+", default=[os.cpu_count(), 2])
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--weights", default=None, help="use these weights (a local path or Hugging Face name) instead of the registry entry's")
    ap.add_argument("--label", default=None, help="name for the CSV row (needed with --weights, so rows do not mix)")
    ap.add_argument("--language", choices=["ky", "en"], default="ky", help="which sample clips: data/sample/ky or data/sample/en")
    ap.add_argument("--out", default=str(OUT_CSV), help="CSV to add the rows to")
    a = ap.parse_args()
    if bool(a.weights) != bool(a.label):
        ap.error("--weights and --label go together")
    if len(a.threads) == 1:
        run_one(a.model, a.threads[0], a.clips, a.weights, a.label, a.language, Path(a.out))
    else:  # one fresh process per thread count
        for t in a.threads:
            extra = ["--weights", a.weights, "--label", a.label] if a.weights else []
            subprocess.run([sys.executable, __file__, a.model, "--threads", str(t), "--clips", str(a.clips), "--language", a.language, "--out", a.out, *extra],
                           check=True)
