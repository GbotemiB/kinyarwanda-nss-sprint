# Check that the environment, the sample data and one small model work end to end.
# Run src/make_sample.py first. Whisper-tiny is poor at Kinyarwanda, so its text will be poor there.
# The aim is only to confirm that audio, model and device work together. No metrics are computed.
# Usage: pixi run python src/smoke_test.py [ky|en] [number of clips to transcribe]
import sys
import time

import pandas as pd
import soundfile as sf

import config
from make_sample import sample_dir, validate_sample

MODEL = "openai/whisper-tiny"


def main(language, n_clips):
    import datasets
    import torch
    import transformers

    device = config.get_device()
    directory = sample_dir(language)
    print(f"language {language} | torch {torch.__version__} | transformers {transformers.__version__} | "
          f"datasets {datasets.__version__} | device {device}")

    problems = validate_sample(directory)
    print(f"Sample check: {'OK' if not problems else problems}")
    if problems:
        sys.exit(1)

    df = pd.read_csv(directory / "sample.csv")
    print(f"{len(df)} clips, {df.speaker_id.nunique()} speakers, "
          f"{df.audio_length.sum():.0f} s of audio in total")

    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL).to(device).eval()
    gc = model.generation_config
    gc.language, gc.task, gc.num_beams, gc.do_sample = config.WHISPER_LANGUAGE[language], "transcribe", 1, False

    for _, row in df.head(n_clips).iterrows():
        audio, sr = sf.read(directory / row["file"], dtype="float32")
        feats = processor.feature_extractor(audio, sampling_rate=sr, return_tensors="pt").input_features
        t0 = time.time()
        with torch.inference_mode():
            ids = model.generate(feats.to(device), generation_config=gc, max_new_tokens=100)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        print(f"\n{row['file']} ({len(audio) / sr:.1f} s, {time.time() - t0:.1f} s to decode)")
        print(f"  reference: {row['reference']}")
        print(f"  whisper-tiny: {text}")
    print("\nSmoke test finished.")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "ky", int(args[1]) if len(args) > 1 else 3)
