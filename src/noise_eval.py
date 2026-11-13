# How do the models cope with noise? Mix noise into a stratified sample of TEST clips at several signal-to-noise ratios (SNR) and score
# every condition with the same scoring as the clean runs (WER and CER, pooled and per-utterance, loops).
# Noise types: white (generated), babble (four clips of other speakers from the same sample, summed), and real recordings from DEMAND
# (Thiemann et al. 2013, CC BY 4.0; cafeteria and street traffic, channel 1, 16 kHz), downloaded once into data/noise/.
# The CDLI recordings are indoor and quiet, so the clean condition is the best case. The mixing is deterministic (seeded per clip).
# Per-clip results hold transcripts: results/noise_<language>/ is git-ignored. The summary table results/noise_<language>_summary.csv is not.
# Resumable: conditions and clips already in the per-clip CSV are skipped.
# Usage: pixi run python src/noise_eval.py <registry model> --language en [--n 200] [--snrs 20 10 5 0] [--noises white babble cafeteria traffic]
#        [--weights PATH --label NAME] [--threads 8] [--device cpu|cuda] [--denoise none|noisereduce|deepfilter [--deepfilter_bin PATH]]
# --denoise cleans every clip (clean and noisy) before recognition, to compare with and without audio cleaning. noisereduce: spectral
# gating (Sainburg, MIT licence), non-stationary mode. deepfilter: DeepFilterNet3 (Schroeter et al., MIT/Apache) through its command-line
# program (release binary, the Python package needs numpy<2), which works at 48 kHz, so clips are resampled 16 -> 48 -> 16 kHz.
# Results get the label <model>+<denoiser> unless --label is given.
# The device changes speed only, not what is measured: run every condition of one model on one device (the GPU can give slightly
# different text than the CPU).
import argparse
import subprocess
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

import config
import data
import models
import scoring

SR = 16000
DEMAND = {"cafeteria": "PCAFETER", "traffic": "STRAFFIC"}  # our name -> DEMAND environment (zip <ENV>_16k.zip on Zenodo record 1227121)
DEMAND_URL = "https://zenodo.org/api/records/1227121/files/{env}_16k.zip/content"
NOISE_DIR = config.DATA_DIR / "noise"
CACHE_DIR = config.DATA_DIR / "noise_cache"
BABBLE_TALKERS = 4
COLUMNS = ["audio_id", "speaker_id", "prompt_type", "audio_length", "reference", "prediction", "prediction_raw", "loop_fixed",
           "seconds", "noise", "snr"]


def clip_seed(audio_id, salt=""):
    """A stable seed per clip (and noise type), so every model hears exactly the same noisy audio."""
    return zlib.crc32(f"{audio_id}|{salt}".encode())


def power(x):
    return float(np.mean(np.square(x, dtype=np.float64)))


def mix_at_snr(clean, noise, snr_db):
    """clean + noise scaled so that 10*log10(P_clean / P_noise) = snr_db (powers over the whole clip). The noise is cut or tiled to the
    clip length. If the mixture would clip, both parts are scaled down together (the SNR stays the same)."""
    clean = np.asarray(clean, dtype=np.float32)
    noise = np.resize(np.asarray(noise, dtype=np.float32), clean.shape)
    p_clean, p_noise = power(clean), power(noise)
    if p_clean == 0 or p_noise == 0:
        return clean.copy()
    mixed = clean + noise * np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    peak = np.max(np.abs(mixed))
    return (mixed / peak * 0.99 if peak > 0.99 else mixed).astype(np.float32)


def white_noise(n, seed):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def babble(target_id, target_speaker, n, pool, seed):
    """BABBLE_TALKERS clips of OTHER speakers from the pool (list of (meta, audio)), each brought to the same power, summed, cut or tiled."""
    rng = np.random.default_rng(seed)
    others = [i for i, (m, _) in enumerate(pool) if m["speaker_id"] != target_speaker and m["audio_id"] != target_id]
    picks = rng.choice(others, size=min(BABBLE_TALKERS, len(others)), replace=False)
    out = np.zeros(n, dtype=np.float32)
    for i in picks:
        x = np.resize(pool[i][1], n).astype(np.float32)
        p = power(x)
        out += x / np.sqrt(p) if p > 0 else x
    return out


def recording_segment(recording, n, seed):
    """A random stretch of n samples from a long noise recording (tiled if the recording is shorter)."""
    if len(recording) <= n:
        return np.resize(recording, n)
    start = int(np.random.default_rng(seed).integers(0, len(recording) - n))
    return recording[start:start + n]


def load_demand(name):
    """Channel 1 of a DEMAND environment, downloaded once (about 110 MB per zip; only ch01.wav is kept). The zip is fetched with curl,
    which retries and resumes a broken download (a slow connection dropped the first try), then removed."""
    env = DEMAND[name]
    path = NOISE_DIR / f"{env}_ch01.wav"
    if not path.exists():
        NOISE_DIR.mkdir(parents=True, exist_ok=True)
        archive_path = NOISE_DIR / f"{env}_16k.zip"
        subprocess.run(["curl", "-fsSL", "--retry", "10", "--retry-all-errors", "-C", "-", "-o", str(archive_path),
                        DEMAND_URL.format(env=env)], check=True)
        with zipfile.ZipFile(archive_path) as archive:
            member = next(m for m in archive.namelist() if m.endswith("ch01.wav"))
            path.write_bytes(archive.read(member))
        archive_path.unlink()
    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR, f"{path} is {sr} Hz, expected {SR}"
    return audio


def make_noise(kind, meta, n, pool, recordings):
    seed = clip_seed(meta["audio_id"], kind)
    if kind == "white":
        return white_noise(n, seed)
    if kind == "babble":
        return babble(meta["audio_id"], meta["speaker_id"], n, pool, seed)
    return recording_segment(recordings[kind], n, seed)


def load_sample(language, n):
    """The stratified test sample (metadata and 16 kHz audio), cached in data/noise_cache/ so every model reads it without downloading."""
    path = CACHE_DIR / f"{language}_test_n{n}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return list(zip(z["metas"].tolist(), list(z["audio"])))
    pool = list(data.iter_audio(language, data.select_clips(language, n, "test"), "test"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    audio = np.empty(len(pool), dtype=object)
    audio[:] = [a for _, a in pool]
    np.savez(path, metas=np.array([m for m, _ in pool], dtype=object), audio=audio)
    return pool


DENOISERS = ["none", "noisereduce", "deepfilter"]
DF_SR = 48000


def denoise(clips, method, deepfilter_bin=None):
    """Cleaned copies of a list of 16 kHz clips. "none" returns them unchanged. Output has the input length, float32."""
    if method == "none":
        return clips
    if method == "noisereduce":
        import noisereduce
        return [noisereduce.reduce_noise(y=x, sr=SR, stationary=False).astype(np.float32) for x in clips]
    if method == "deepfilter":
        assert deepfilter_bin and Path(deepfilter_bin).exists(), "deepfilter needs --deepfilter_bin (the DeepFilterNet release program)"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "out").mkdir()
            names = [f"c{i:05d}.wav" for i in range(len(clips))]
            for name, x in zip(names, clips):
                sf.write(tmp / name, resample_poly(x, DF_SR // SR, 1).astype(np.float32), DF_SR, subtype="FLOAT")
            # one call for all clips, so the model loads once; -D removes the model's delay so the output lines up with the input
            subprocess.run([str(deepfilter_bin), "-D", "-o", str(tmp / "out"), *[str(tmp / n) for n in names]], check=True,
                           capture_output=True)
            out = []
            for name, x in zip(names, clips):
                y, sr = sf.read(tmp / "out" / name, dtype="float32")
                assert sr == DF_SR, f"deep-filter wrote {sr} Hz"
                out.append(fit_length(resample_poly(y, 1, DF_SR // SR).astype(np.float32), len(x)))
            return out
    raise ValueError(f"unknown denoiser {method}")


def fit_length(x, n):
    """Cut or zero-pad x to n samples (resampling can change the length by a few samples)."""
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def conditions(noises, snrs):
    """("clean", None) first, then every noise at every SNR."""
    return [("clean", None)] + [(kind, snr) for kind in noises for snr in snrs]


def summarise(df, language, label):
    """One summary row per (noise, snr) with the usual scoring. Kinyarwanda also gets the CDLI-style columns."""
    rows = []
    speakers = data.load_speaker_metadata(language)
    for (noise, snr), g in df.groupby(["noise", "snr"], dropna=False, sort=False):
        scored = scoring.prepare(g).merge(speakers, on="speaker_id", how="left")
        s = scoring.score(scored)
        keys = ["WER", "CER", "utt_WER", "utt_CER", "loops"] + (["WER_cdli", "CER_cdli", "utt_WER_cdli"] if language == "ky" else [])
        rows.append({"model": label, "noise": noise, "snr": snr, "clips": len(g), **{k: s[k] for k in keys}})
    return pd.DataFrame(rows)


def run(name, language, n, snrs, noises, threads, weights=None, label=None, device="cpu", denoiser="none", deepfilter_bin=None):
    label = label or (name if denoiser == "none" else f"{name}+{denoiser}")
    out = config.RESULTS_DIR / f"noise_{language}" / f"{label}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out, keep_default_na=False) if out.exists() else pd.DataFrame(columns=COLUMNS)
    done_keys = {(r["noise"], str(r["snr"]), r["audio_id"]) for _, r in done.iterrows()}
    pool = load_sample(language, n)
    recordings = {k: load_demand(k) for k in noises if k in DEMAND}
    model = models.load_model(name, num_threads=threads, device=device, repo=weights)
    model.transcribe([np.zeros(SR, dtype=np.float32)])  # warm-up
    for kind, snr in conditions(noises, snrs):
        todo = [(m, a) for m, a in pool if (kind, str(snr if snr is not None else ""), m["audio_id"]) not in done_keys]
        t0 = time.time()
        rows = []
        mixed = [audio if kind == "clean" else mix_at_snr(audio, make_noise(kind, meta, len(audio), pool, recordings), snr)
                 for meta, audio in todo]
        t_dn = time.time()
        mixed = denoise(mixed, denoiser, deepfilter_bin) if mixed else mixed
        dn_s = time.time() - t_dn
        for (meta, audio), x in zip(todo, mixed):
            t = time.time()
            pred = model.transcribe([x])[0]
            raw = getattr(model, "last_raw", [pred])[0]
            fixed = bool(getattr(model, "last_fixed", [False])[0])
            rows.append({"audio_id": meta["audio_id"], "speaker_id": meta["speaker_id"], "prompt_type": meta["prompt_type"],
                         "audio_length": meta["audio_length"], "reference": meta["transcription"], "prediction": pred,
                         "prediction_raw": raw, "loop_fixed": fixed, "seconds": round(time.time() - t, 3), "noise": kind,
                         "snr": "" if snr is None else snr})
        if rows:
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"{label} {kind} {snr}: {len(rows)} clips in {time.time() - t0:.0f} s (denoising {dn_s:.0f} s)", flush=True)
    df = pd.read_csv(out, keep_default_na=False)
    df["snr"] = df["snr"].replace("", np.nan)
    summary = summarise(df, language, label)
    summary_csv = config.RESULTS_DIR / f"noise_{language}_summary.csv"
    if summary_csv.exists():
        old = pd.read_csv(summary_csv)
        summary = pd.concat([old[old["model"] != label], summary], ignore_index=True)
    summary.to_csv(summary_csv, index=False)
    print(summary[summary["model"] == label].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(models.MODELS))
    ap.add_argument("--language", choices=["ky", "en"], required=True)
    ap.add_argument("--n", type=int, default=200, help="test clips, stratified by speaker and prompt type")
    ap.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5, 0])
    ap.add_argument("--noises", nargs="+", default=["white", "babble", *DEMAND], choices=["white", "babble", *DEMAND])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda; ONNX models always run on the CPU")
    ap.add_argument("--label", default=None)
    ap.add_argument("--denoise", choices=DENOISERS, default="none", help="clean the audio before recognition")
    ap.add_argument("--deepfilter_bin", default=None, help="path to the DeepFilterNet deep-filter program (for --denoise deepfilter)")
    a = ap.parse_args()
    if a.weights and not a.label:
        ap.error("--weights needs --label, so the results do not mix with the registry model's")
    run(a.model, a.language, a.n, [int(s) if float(s).is_integer() else s for s in a.snrs], a.noises, a.threads, a.weights, a.label, a.device, a.denoise,
        a.deepfilter_bin)
