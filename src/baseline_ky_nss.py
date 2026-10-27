# Step 3: baseline WER/CER for the CDLI Kinyarwanda non-standard speech model on the test split.
# Run in Colab with a GPU (Runtime > Change runtime type > T4 GPU).
# pip install -q transformers datasets jiwer pandas accelerate
import re, time, zlib, torch, pandas as pd, jiwer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()  # hide repeated max_length / attention-mask warnings (harmless for Whisper)
from datasets import load_dataset, Audio
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
from huggingface_hub import login

login()
REPO = "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0"
MODEL = "cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0"
LANGUAGE = "sw"   # CDLI decodes unsupported languages with the closest Whisper language. CHECK the model card.
N_LIMIT = None    # set to e.g. 20 for a quick sanity test first
BATCH_SIZE = 16   # T4 (16 GB): 16 is safe for large-v3 in fp16. Lower to 8 if you get "CUDA out of memory".
META = "results/ky_metadata_merged.csv"  # saved by analyze_ky_metadata.py

# --- data: download only the test parquet files
ds = load_dataset(REPO, data_files={"test": "data/test-*.parquet"}, split="test",
                  verification_mode="no_checks")  # skip check that all 4 splits exist
ds = ds.cast_column("audio", Audio(sampling_rate=16000))
if N_LIMIT:
    ds = ds.select(range(N_LIMIT))
meta = pd.read_csv(META)[["audio_id", "severity_speech_impairment", "type_nonstandard_speech"]]

# Fixed repetition rule: short real words (mu, ku, i, ni...) are not counted as part-word stutters,
# so "mu muhanda" stays, but "mu mu mu gihe" -> "mu gihe" and "nyo nyohereza" -> "nyohereza".
STOP = {"mu", "i", "ku", "ni", "na", "u", "a", "ya", "ka", "ba", "ha", "kwa", "nk", "no"}
def _w(t): return re.sub(r"[^\w' ]", " ", str(t).lower()).split()
def is_rep(a, b): return a == b or (a not in STOP and len(a) < len(b) and b.startswith(a))
def fluent(t):
    w = _w(t)
    return " ".join(x for i, x in enumerate(w) if not (i + 1 < len(w) and is_rep(x, w[i + 1])))

# --- model: fp16 on GPU, batched, same decoding as CDLI (greedy, transcribe)
assert torch.cuda.is_available(), "No GPU found. In Colab: Runtime > Change runtime type > T4 GPU"
DEVICE, DTYPE = "cuda", torch.float16
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL, dtype=DTYPE, attn_implementation="sdpa", low_cpu_mem_usage=True).to(DEVICE).eval()
gc = model.generation_config  # set decoding options here (avoids the "generation_config" warnings)
print("Model's own language setting:", getattr(gc, "language", None), "| using:", LANGUAGE)
gc.language, gc.task, gc.num_beams, gc.do_sample = LANGUAGE, "transcribe", 1, False

def get_array(a):  # works with both old (dict) and new (AudioDecoder) datasets audio formats
    if isinstance(a, dict):
        return a["array"]
    return a.get_all_samples().data.squeeze(0).numpy()

def compression_ratio(text):  # Whisper's standard loop check: repeated text compresses very well
    b = text.encode()
    return len(b) / len(zlib.compress(b)) if b else 0.0

LOOP_THRESHOLD = 2.4  # Whisper default. On our baseline it caught all 17 loops with no false alarms.

@torch.inference_mode()
def transcribe(arrays):
    feats = processor.feature_extractor(arrays, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(DEVICE, DTYPE)
    raw = processor.batch_decode(model.generate(feats, generation_config=gc, max_new_tokens=200),
                                 skip_special_tokens=True)
    fixed, used = list(raw), [False] * len(raw)
    bad = [i for i, t in enumerate(raw) if compression_ratio(t) > LOOP_THRESHOLD]
    if bad:  # re-decode only looping clips, blocking repeated 4-word sequences
        ids = model.generate(feats[bad], generation_config=gc, max_new_tokens=200, no_repeat_ngram_size=4)
        for i, t in zip(bad, processor.batch_decode(ids, skip_special_tokens=True)):
            fixed[i], used[i] = t, True
    return raw, fixed, used

transcribe([get_array(ds[0]["audio"])])  # warm-up so timing is fair
rows = []
for start in range(0, len(ds), BATCH_SIZE):
    batch = ds[start:start + BATCH_SIZE]
    torch.cuda.synchronize(); t0 = time.time()
    raws, preds, used = transcribe([get_array(a) for a in batch["audio"]])
    torch.cuda.synchronize(); per_clip = (time.time() - t0) / len(preds)
    for i, pred in enumerate(preds):
        rows.append({"audio_id": batch["audio_id"][i], "speaker_id": batch["speaker_id"][i].strip(),
                     "prompt_type": batch["prompt_type"][i], "audio_length": batch["audio_length"][i],
                     "reference": batch["transcription"][i], "prediction": pred.strip(),
                     "prediction_raw": raws[i].strip(), "loop_fixed": used[i],
                     "seconds": per_clip})
    print(f"  {min(start + BATCH_SIZE, len(ds))}/{len(ds)} clips done", end="\r")
print()
df = pd.DataFrame(rows).merge(meta, on="audio_id", how="left")
df["fluent_text"] = df.reference.map(fluent)

# --- scoring: Whisper BasicTextNormalizer, corpus-level (pooled) WER, like CDLI
norm = BasicTextNormalizer()
def n(x): return norm(str(x)).strip()
df["ref_n"], df["pred_n"], df["fluent_n"] = df.reference.map(n), df.prediction.map(n), df.fluent_text.map(n)
df["raw_n"] = df.prediction_raw.map(n)
df = df[df.ref_n != ""]

def score(g, ref="ref_n"):
    return pd.Series({"utts": len(g),
                      "WER": round(jiwer.wer(list(g[ref]), list(g.pred_n)) * 100, 1),
                      "CER": round(jiwer.cer(list(g[ref]), list(g.pred_n)) * 100, 1)})

df["near_25s_cap"] = df.audio_length >= 24.9
# CDLI also reports per-utterance averaged WER: WER per utterance, capped at 1.0, then averaged.
# For severity groups they average per speaker first, then within the group.
df["utt_wer"] = [min(1.0, jiwer.wer(r, p)) for r, p in zip(df.ref_n, df.pred_n)]
print("== Per-utterance averaged WER (CDLI style):", round(df.utt_wer.mean() * 100, 1))
spk_avg = df.groupby(["severity_speech_impairment", "speaker_id"]).utt_wer.mean()
print("== By severity (speaker-averaged, CDLI style):\n",
      (spk_avg.groupby(level=0).mean() * 100).round(1), "\n")
print(f"== Loops detected and re-decoded: {df.loop_fixed.sum()} of {len(df)}")
raw_wer = jiwer.wer(list(df.ref_n), list(df.raw_n)) * 100
print(f"== Plain greedy (no loop fix, CDLI-comparable): WER {raw_wer:.1f}, "
      f"CER {jiwer.cer(list(df.ref_n), list(df.raw_n)) * 100:.1f}")
print("== Overall WITH loop fix (verbatim reference):\n", score(df))
print("\n== Overall (fluent reference, repetitions removed):\n", score(df, "fluent_n"))
for col in ["severity_speech_impairment", "speaker_id", "prompt_type", "near_25s_cap"]:
    print(f"\n== By {col}:\n", df.groupby(col)[["ref_n", "pred_n"]].apply(score))
print(f"\n== Speed: about {df.seconds.median():.2f} s per clip (batch {BATCH_SIZE}) on "
      f"{torch.cuda.get_device_name(0)}, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

# --- worst examples for error analysis
print("\n== 10 worst utterances:")
for _, r in df.sort_values("utt_wer", ascending=False).head(10).iterrows():
    print(f"  [{r.severity_speech_impairment}, {r.audio_length:.1f}s] WER={r.utt_wer:.2f}\n"
          f"    REF : {r.reference}\n    PRED: {r.prediction}")

df.to_csv("results/baseline_ky_nss_test.csv", index=False)
print("\nSaved results/baseline_ky_nss_test.csv")
