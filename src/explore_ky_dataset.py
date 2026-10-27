# Explore the CDLI Kinyarwanda non-standard speech dataset (run in Colab).
# pip install -q datasets huggingface_hub pandas
from huggingface_hub import login, list_repo_files, hf_hub_download
from datasets import load_dataset, get_dataset_split_names
import pandas as pd

REPO = "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0"
login()  # paste your Hugging Face token (the account that has access)

# 1. What files are in the repo? (speaker metadata should be here)
files = list_repo_files(REPO, repo_type="dataset")
print("\n".join(files))

# 2. Load any metadata tables and count speakers by group
for f in files:
    if f.endswith((".csv", ".tsv", ".json", ".jsonl")):
        path = hf_hub_download(REPO, f, repo_type="dataset")
        if f.endswith((".csv", ".tsv")):
            df = pd.read_csv(path, sep="\t" if f.endswith(".tsv") else ",")
        else:
            df = pd.read_json(path, lines=f.endswith(".jsonl"))
        print(f"\n===== {f}  shape={df.shape}")
        print(df.head())
        for col in df.columns:
            if 1 < df[col].nunique() <= 15:  # small categories: severity, type, gender, split...
                print(f"\n-- {col}\n{df[col].value_counts(dropna=False)}")

# 3. Peek at one example per split (streaming, so no big download)
for split in get_dataset_split_names(REPO):
    ex = next(iter(load_dataset(REPO, split=split, streaming=True)))
    print(f"\n===== split: {split}")
    for k, v in ex.items():
        print(f"  {k}: {'<audio>' if k == 'audio' else v}")
