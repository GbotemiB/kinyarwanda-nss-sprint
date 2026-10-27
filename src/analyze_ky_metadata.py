# Step 2: analyse the Kinyarwanda dataset using only the metadata files (no audio download).
# pip install -q huggingface_hub pandas
import os, re, itertools
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0"
os.makedirs("results", exist_ok=True)
m = pd.read_csv(hf_hub_download(REPO, "metadata.csv", repo_type="dataset"))
s = pd.read_csv(hf_hub_download(REPO, "speaker_metadata.csv", repo_type="dataset"))

# --- 0. Clean: strip spaces (e.g. "RW004 "), fix spelling, find broken rows
for df in (m, s):
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
s["etiology"] = s["etiology"].replace("Unkown", "Unknown")
print("== Rows with an odd recording_device (possible shifted/broken row):")
print(m[m.recording_device != "speech data collection app"].T, "\n")

df = m.merge(s, on="speaker_id", how="left")
print("Utterances with no speaker metadata:", df.gender.isna().sum(), "\n")

# --- 1. Speakers per split, and speakers that appear in more than one split
sev, typ = "severity_speech_impairment", "type_nonstandard_speech"
print("== Unique speakers per split:\n", df.groupby("split").speaker_id.nunique(), "\n")
multi = df.groupby("speaker_id").split.agg(lambda x: ",".join(sorted(set(x))))
print("== Split combinations per speaker:\n", multi.value_counts(), "\n")
spk = df.drop_duplicates(["speaker_id", "split"])
print("== Speakers by split x severity:\n", pd.crosstab(spk.split, spk[sev]), "\n")
print("== Speakers by split x impairment type:\n", pd.crosstab(spk.split, spk[typ]), "\n")
print("== Utterances by split x severity:\n", pd.crosstab(df.split, df[sev]), "\n")

# --- 2. Audio length (Whisper and the CDLI API handle max 30 s per clip)
print("== Audio length (seconds):\n", df.audio_length.describe().round(2))
print("Clips over 30 s:", (df.audio_length > 30).sum())
print(df.groupby(sev).audio_length.median().round(2), "\n")

# --- 3. Prompt overlap between splits (same prompt_id in two splits)
prompts = df.groupby("split").prompt_id.apply(set)
print("== Shared prompt_ids between splits:")
for a, b in itertools.combinations(prompts.index, 2):
    print(f"  {a} & {b}: {len(prompts[a] & prompts[b])}")
print("Total unique prompts:", df.prompt_id.nunique(), "\n")

# --- 4. Stuttering repetitions in the transcripts (simple word-level rule)
def norm(t):
    return re.sub(r"[^\w' ]", " ", str(t).lower()).split()

def is_rep(a, b):  # "buri buri" (whole word) or "bu buri" (part word)
    return a == b or (len(a) < len(b) and b.startswith(a))

def count_reps(t):
    w = norm(t)
    return sum(is_rep(a, b) for a, b in zip(w, w[1:]))

def fluent(t):  # remove the repeated attempts, keep the final word
    w = norm(t)
    return " ".join(x for i, x in enumerate(w) if not (i + 1 < len(w) and is_rep(x, w[i + 1])))

df["n_words"] = df.transcription.map(lambda t: len(norm(t)))
df["n_reps"] = df.transcription.map(count_reps)
df["fluent_text"] = df.transcription.map(fluent)
rate = df.groupby(sev).apply(lambda g: g.n_reps.sum() / g.n_words.sum() * 100).round(1)
print("== Repeated words per 100 words, by severity:\n", rate)
print("Utterances with at least one repetition:", (df.n_reps > 0).mean().round(3), "\n")
print("== Examples (verbatim -> fluent):")
for _, r in df[df.n_reps > 0].sample(8, random_state=0).iterrows():
    print(f"  [{r[sev]}] {r.transcription}\n      -> {r.fluent_text}")

# --- 5. Save for later steps
df.drop(columns=["file_name"]).to_csv("results/ky_metadata_merged.csv", index=False)
print("\nSaved results/ky_metadata_merged.csv")
