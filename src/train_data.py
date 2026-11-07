# Data for fine-tuning: label cleaning, loading a split, a dataset that decodes audio when it is needed,
# and the batch collator for CTC training.
import re
import unicodedata
from dataclasses import dataclass

import torch

import config
from make_sample import decode_audio

SR = 16000
VOCAB_CHARS = set("abcdefghijklmnopqrstuvwxyz' ")  # the characters the model can output
SPLIT_FILES = {"train": "data/train-*.parquet", "validation": "data/validation-*.parquet",
               "test": "data/test-*.parquet", "extra": "data/extra-*.parquet"}  # extra: only for personalisation
SMOKE_FILES = {"train": "data/train-00000-of-00012.parquet", "validation": "data/validation-*.parquet",
               "test": "data/test-00000-of-00002.parquet", "extra": "data/extra-00000-of-00002.parquet"}
EN_SMOKE_FILES = {"train": "data/train-00000-of-00006.parquet", "validation": "data/validation-*.parquet",  # Rwandan English shards
                  "test": "data/test-00000-of-00002.parquet", "extra": "data/extra-00000-of-00001.parquet"}


def clean_label(text):
    """Training target: lower case, only the model's characters. Punctuation becomes a space, accents are
    dropped (é -> e), digits are removed. Stutter repetitions are kept (verbatim targets)."""
    text = str(text).lower().replace("’", "'").replace("‘", "'")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = "".join(ch if ch in VOCAB_CHARS else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def check_no_overlap(train_speakers, others):
    """Fail if any speaker is in train and in another split. `others` maps a split name to its speakers."""
    for name, speakers in others.items():
        shared = set(train_speakers) & set(speakers)
        assert not shared, f"speaker overlap between train and {name}: {sorted(shared)}"


def split_speakers(language="ky"):
    """{split name: set of speaker IDs} from metadata.csv (stripped). Splits: train, dev, test, extra.
    language: "ky" (Kinyarwanda) or "en" (Rwandan English)."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    m = pd.read_csv(hf_hub_download(config.REPOS[language], "metadata.csv", repo_type="dataset"))
    m["speaker_id"] = m["speaker_id"].str.strip()
    return {split: set(g["speaker_id"]) for split, g in m.groupby("split")}


def smoke_files(language):
    """The one-shard-per-split files for quick checks (the two datasets have different shard counts)."""
    return SMOKE_FILES if language == "ky" else EN_SMOKE_FILES


def load_split(split, smoke=False, max_clips=None, language="ky"):
    """A Hugging Face dataset of one split. Audio is kept as bytes (decoded later by soundfile, which avoids
    the torchcodec and ffmpeg setup). Clips with an empty target are dropped. smoke=True reads one shard only.
    language: "ky" (Kinyarwanda) or "en" (Rwandan English); both use the same split file patterns."""
    from datasets import Audio, load_dataset

    files = (smoke_files(language) if smoke else SPLIT_FILES)[split]
    ds = load_dataset(config.REPOS[language], data_files={split: files}, split=split, verification_mode="no_checks")
    ds = ds.cast_column("audio", Audio(decode=False))
    ds = ds.filter(lambda t: clean_label(t) != "", input_columns="transcription")
    if max_clips:
        ds = ds.select(range(min(max_clips, len(ds))))
    return ds


def filter_speaker(ds, speaker):
    """The rows of one speaker (speaker IDs have trailing spaces in places)."""
    return ds.filter(lambda s: s.strip() == speaker, input_columns="speaker_id")


class SpeechDataset(torch.utils.data.Dataset):
    """Wraps a Hugging Face dataset. Each item is the decoded 16 kHz audio and the label ids."""

    def __init__(self, ds, tokenizer):
        self.ds, self.tokenizer = ds, tokenizer

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[i]
        return {"audio": decode_audio(row["audio"]["bytes"]),
                "labels": self.tokenizer(clean_label(row["transcription"])).input_ids}


def pad_labels(label_lists, pad_value=-100):
    """Pad label id lists to one tensor. The padding is -100, which the CTC loss ignores."""
    longest = max(len(x) for x in label_lists)
    out = torch.full((len(label_lists), longest), pad_value, dtype=torch.long)
    for i, ids in enumerate(label_lists):
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


@dataclass
class CtcCollator:
    feature_extractor: object

    def __call__(self, items):
        feats = self.feature_extractor([x["audio"] for x in items], sampling_rate=SR, padding=True,
                                       return_tensors="pt")
        return {"input_features": feats["input_features"], "attention_mask": feats["attention_mask"],
                "labels": pad_labels([x["labels"] for x in items])}
