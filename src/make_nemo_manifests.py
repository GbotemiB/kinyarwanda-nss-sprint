# Export CDLI parquet splits to 16 kHz mono wav files and NeMo manifests (one JSON line per clip with the audio path,
# the duration and the text). The text is the training target from train_data.clean_label (verbatim, lower case).
# Audio and manifests must stay out of git (data/ is ignored). The `extra` split is not exported here on purpose.
# Resumable: wav files that already exist are kept, and the manifest is rebuilt from them.
# Usage: python src/make_nemo_manifests.py --out data/nemo --splits train validation test
#        Rwandan English: add --language en (and use another --out folder, for example data/nemo_en)
#        Quick check: --smoke --max_clips 64
import argparse
import json
from pathlib import Path

import soundfile as sf

import config
import train_data
from make_sample import SR, decode_audio


def wav_name(audio_id):
    """File name for a clip. Characters that are not safe in file names become underscores."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(audio_id)) + ".wav"


def manifest_line(audio_path, duration, text, **extra):
    """One manifest line: the three fields NeMo needs, plus optional extra fields (NeMo ignores them)."""
    return json.dumps({"audio_filepath": str(audio_path), "duration": round(float(duration), 3), "text": text, **extra},
                      ensure_ascii=False)


def export_rows(rows, out_dir, split):
    """Write one wav per row to out_dir/<split>/wavs and the manifest out_dir/<split>.json.
    Each row has audio (a dict with the audio bytes), audio_id, transcription and speaker_id. Rows whose cleaned text
    is empty are skipped. Returns (manifest path, clips written, hours)."""
    out_dir = Path(out_dir)
    wav_dir = out_dir / split / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / f"{split}.json"
    lines, seconds = [], 0.0
    for row in rows:
        text = train_data.clean_label(row["transcription"])
        if not text:
            continue
        wav = wav_dir / wav_name(row["audio_id"])
        if wav.exists():
            duration = sf.info(str(wav)).duration
        else:
            audio = decode_audio(row["audio"]["bytes"])
            sf.write(str(wav), audio, SR)
            duration = len(audio) / SR
        seconds += duration
        lines.append(manifest_line(wav, duration, text, audio_id=row["audio_id"], speaker_id=str(row["speaker_id"]).strip()))
    manifest.write_text("\n".join(lines) + "\n")
    return manifest, len(lines), seconds / 3600


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.ROOT / "data" / "nemo"))
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"], choices=["train", "validation", "test"])
    ap.add_argument("--max_clips", type=int, default=None, help="only the first clips of each split (quick checks)")
    ap.add_argument("--smoke", action="store_true", help="read one shard per split (small download)")
    ap.add_argument("--language", choices=["ky", "en"], default="ky", help="ky: Kinyarwanda dataset; en: Rwandan English dataset")
    a = ap.parse_args()
    config.hf_login()
    for split in a.splits:
        ds = train_data.load_split(split, smoke=a.smoke, max_clips=a.max_clips, language=a.language)
        manifest, n, hours = export_rows(ds, a.out, split)
        print(f"{split}: {n} clips, {hours:.1f} h -> {manifest}")
