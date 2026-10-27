# Download a small sample of a test split for quick checks, for Kinyarwanda (ky) or English (en).
# Reads only the needed parts of one parquet shard (no full download), picks clips from several
# speakers, and writes 16 kHz mono WAV files plus sample.csv to data/sample/<language>/.
# Usage: pixi run python src/make_sample.py [ky|en] [N clips] [clips per speaker]
import io
import sys

import numpy as np
import pandas as pd
import soundfile as sf

import config

SR = 16000
SHARD = "data/test-00000-of-00002.parquet"
CSV_COLUMNS = ["audio_id", "file", "speaker_id", "prompt_type", "audio_length", "reference"]


def sample_dir(language):
    return config.DATA_DIR / "sample" / language


def to_mono(array):
    """Return float32 mono audio. Accepts (samples,), (samples, channels) or (channels, samples)."""
    a = np.asarray(array, dtype=np.float32)
    if a.ndim == 1:
        return a
    channel_axis = 0 if a.shape[0] < a.shape[1] else 1
    return a.mean(axis=channel_axis)


def decode_audio(audio_bytes):
    """Decode audio bytes (wav, flac...) to 16 kHz mono float32."""
    array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    array = to_mono(array)
    if sr != SR:
        import torch
        import torchaudio

        array = torchaudio.functional.resample(torch.from_numpy(array), sr, SR).numpy()
    return array


def pick_rows(speaker_ids, n, per_speaker):
    """Pick up to n row indices, taking turns across speakers, at most per_speaker rows each."""
    by_speaker = {}
    for i, spk in enumerate(speaker_ids):
        by_speaker.setdefault(spk, []).append(i)
    picked = []
    for k in range(per_speaker):
        for rows in by_speaker.values():
            if k < len(rows) and len(picked) < n:
                picked.append(rows[k])
    return sorted(picked)


def build_row(example, file_name):
    return {
        "audio_id": example["audio_id"],
        "file": file_name,
        "speaker_id": example["speaker_id"].strip(),
        "prompt_type": example["prompt_type"],
        "audio_length": example["audio_length"],
        "reference": example["transcription"],
    }


def validate_sample(directory):
    """Check sample.csv and the WAV files. Return a list of problems (empty if all is fine)."""
    problems = []
    df = pd.read_csv(directory / "sample.csv")
    for _, row in df.iterrows():
        path = directory / row["file"]
        if not path.exists():
            problems.append(f"missing file {row['file']}")
            continue
        info = sf.info(path)
        if info.samplerate != SR:
            problems.append(f"{row['file']}: sample rate {info.samplerate}, expected {SR}")
        if info.channels != 1:
            problems.append(f"{row['file']}: {info.channels} channels, expected 1")
        if info.duration <= 0:
            problems.append(f"{row['file']}: empty audio")
        if row["reference"] != row["reference"] or not str(row["reference"]).strip():
            problems.append(f"{row['file']}: empty reference")
    return problems


def main(language, n, per_speaker):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    config.hf_login()
    repo = config.REPOS[language]
    out = sample_dir(language)
    out.mkdir(parents=True, exist_ok=True)

    with HfFileSystem().open(f"datasets/{repo}/{SHARD}", "rb") as f:
        pf = pq.ParquetFile(f)
        # Cheap pass: every column except audio, to choose clips across speakers.
        columns = [c for c in pf.schema_arrow.names if c != "audio"]
        meta = pf.read(columns=columns).to_pylist()
        chosen = pick_rows([r["speaker_id"].strip() for r in meta], n, per_speaker)

        # Download only the row groups that hold the chosen clips.
        starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
        rows = []
        for g in range(pf.num_row_groups):
            wanted = [i for i in chosen if starts[g] <= i < starts[g + 1]]
            if not wanted:
                continue
            group = pf.read_row_group(g, columns=["audio"]).to_pylist()
            for i in wanted:
                name = f"clip_{len(rows):03d}.wav"
                sf.write(out / name, decode_audio(group[i - starts[g]]["audio"]["bytes"]), SR)
                rows.append(build_row(meta[i], name))
                print(f"  saved {len(rows)}/{len(chosen)}", end="\r")
    print()
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(out / "sample.csv", index=False)
    print(f"Saved {len(rows)} {language} clips from {len({r['speaker_id'] for r in rows})} speakers to {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "ky", int(args[1]) if len(args) > 1 else 20,
         int(args[2]) if len(args) > 2 else 4)
