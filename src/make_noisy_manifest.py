# Noise augmentation for NeMo fine-tuning, done once before training: a copy of the train manifest in which a share of the clips is
# replaced by a noisy version (one fixed noisy copy per chosen clip, seeded per clip, so a rerun gives the same files).
# Noise types: white, babble (four other TRAIN speakers, from the same manifest) and DEMAND recordings of environments that the noise
# evaluation does NOT use (src/noise_eval.py tests with cafeteria and traffic), so test noise is never heard in training.
# The validation manifest is copied unchanged: the checkpoint is still chosen on clean dev clips.
# Usage: python src/make_noisy_manifest.py --manifests /marimo/work/nemo_ky --out /marimo/work/nemo_ky_noisy [--fraction 0.5]
#        [--snr_min 0 --snr_max 20]
import argparse
import json
import shutil
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

import noise_eval

TRAIN_DEMAND = {"restaurant": "PRESTO", "bus": "TBUS", "square": "SPSQUARE", "kitchen": "DKITCHEN"}
KINDS = ["white", "babble", *TRAIN_DEMAND]


def read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def speaker_of(row):
    """The speaker of a manifest row: the speaker_id field if the manifest has one, otherwise the wav file name (each clip its own
    speaker, so babble can only exclude the clip itself)."""
    return row["speaker_id"] if "speaker_id" in row else row["audio_filepath"]


def plan(rows, fraction, snr_min, snr_max, salt="noise-aug"):
    """For every row: None (kept clean) or (noise kind, SNR in dB). Seeded per clip, so the plan does not depend on row order."""
    out = []
    for row in rows:
        rng = np.random.default_rng(zlib.crc32(f"{row['audio_filepath']}|{salt}".encode()))
        if rng.random() >= fraction:
            out.append(None)
            continue
        out.append((KINDS[int(rng.integers(len(KINDS)))], round(float(rng.uniform(snr_min, snr_max)), 1)))
    return out


def babble_pool(rows, size, seed=0):
    """A fixed pool of train clips (manifest rows) to draw babble talkers from, so the whole train set is not read into memory."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(rows), size=min(size, len(rows)), replace=False)
    return [({"audio_id": rows[i]["audio_filepath"], "speaker_id": speaker_of(rows[i])}, sf.read(rows[i]["audio_filepath"], dtype="float32")[0])
            for i in sorted(picks)]


def load_train_demand(kinds):
    """Channel 1 of each DEMAND environment used for training (downloaded once, like the test environments)."""
    noise_eval.DEMAND.update(TRAIN_DEMAND)  # load_demand looks the environment up by our name
    return {k: noise_eval.load_demand(k) for k in kinds if k in TRAIN_DEMAND}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True, help="folder with train.json and validation.json (src/make_nemo_manifests.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fraction", type=float, default=0.5, help="share of train clips replaced by a noisy copy")
    ap.add_argument("--snr_min", type=float, default=0.0)
    ap.add_argument("--snr_max", type=float, default=20.0)
    ap.add_argument("--babble_pool", type=int, default=400, help="train clips the babble talkers are drawn from")
    a = ap.parse_args()
    src, out = Path(a.manifests), Path(a.out)
    wav_dir = out / "train_noisy" / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(src / "train.json")
    choices = plan(rows, a.fraction, a.snr_min, a.snr_max)
    pool = babble_pool(rows, a.babble_pool)
    recordings = load_train_demand(KINDS)
    lines, counts = [], {}
    for row, choice in zip(rows, choices):
        if choice is None:
            lines.append(row)
            continue
        kind, snr = choice
        target = wav_dir / Path(row["audio_filepath"]).name
        if not target.exists():
            clean, sr = sf.read(row["audio_filepath"], dtype="float32")
            assert sr == noise_eval.SR, f"{row['audio_filepath']} is {sr} Hz"
            meta = {"audio_id": row["audio_filepath"], "speaker_id": speaker_of(row)}
            seed = zlib.crc32(f"{row['audio_filepath']}|{kind}".encode())
            if kind == "white":
                noise = noise_eval.white_noise(len(clean), seed)
            elif kind == "babble":
                noise = noise_eval.babble(meta["audio_id"], meta["speaker_id"], len(clean), pool, seed)
            else:
                noise = noise_eval.recording_segment(recordings[kind], len(clean), seed)
            sf.write(str(target), noise_eval.mix_at_snr(clean, noise, snr), sr)
        lines.append({**row, "audio_filepath": str(target), "noise": kind, "snr": snr})
        counts[kind] = counts.get(kind, 0) + 1
    (out / "train.json").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in lines) + "\n", encoding="utf-8")
    shutil.copy(src / "validation.json", out / "validation.json")
    print(f"{len(rows)} train clips, {sum(counts.values())} noisy ({counts}), SNR {a.snr_min} to {a.snr_max} dB. Wrote {out / 'train.json'}")


if __name__ == "__main__":
    main()
