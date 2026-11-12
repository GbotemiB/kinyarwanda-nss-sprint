# CPU timing of CDLI Whisper large-v3 in CTranslate2 int8 (faster-whisper), for the paper's CPU table (paper review item REV-5).
# Runs outside the pixi environment, because faster-whisper and CTranslate2 are not project dependencies:
#   uv venv ct2 && uv pip install --python ct2/bin/python faster-whisper "ctranslate2>=4" transformers torch soundfile pandas
#   ct2/bin/ct2-transformers-converter --model cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0 \
#       --output_dir whisper-ky-cdli-ct2-int8 --quantization int8
#   (the CDLI repo has no tokenizer.json: copy it, unchanged, from openai/whisper-large-v3, and copy preprocessor_config.json)
#   ct2/bin/python scripts/ct2_whisper_benchmark.py whisper-ky-cdli-ct2-int8 10   (then 2)
# Each thread count runs in its own process. The printed row was appended to results/cpu_benchmark.csv with src/cpu_benchmark.append_row.
# Speed only: the accuracy of the int8 conversion was not measured.
# One process per thread count; prints a row like cpu_benchmark.py. Usage: python time_ct2.py <model_dir> <threads>
import resource, statistics, sys, time
from pathlib import Path
import pandas as pd, soundfile as sf
from faster_whisper import WhisperModel
model_dir, threads = sys.argv[1], int(sys.argv[2])
d = str(Path(__file__).resolve().parents[1] / "data" / "sample" / "ky")  # written by src/make_sample.py
files = list(pd.read_csv(f"{d}/sample.csv")["file"])[:10]
audio = [sf.read(f"{d}/{f}", dtype="float32")[0] for f in files]
t0 = time.time(); m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1); load = time.time() - t0
opts = dict(language="sw", task="transcribe", beam_size=1, best_of=1, temperature=0.0, condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False, max_new_tokens=444)
list(m.transcribe(audio[0], **opts)[0])  # warm-up, not timed
secs = []
for a in audio:
    t = time.time(); segs, _ = m.transcribe(a, **opts); "".join(s.text for s in segs); secs.append(time.time() - t)
audio_s = sum(len(a) for a in audio) / 16000
print({"model": "whisper-ky-cdli-ct2-int8", "threads": threads, "clips": len(audio), "audio_s": round(audio_s, 1), "load_s": round(load, 1),
       "median_s_per_clip": round(statistics.median(secs), 3), "mean_s_per_clip": round(statistics.mean(secs), 3), "max_s_per_clip": round(max(secs), 3),
       "real_time_factor": round(sum(secs) / audio_s, 3), "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), "cpu": "Apple M1 Pro"})
