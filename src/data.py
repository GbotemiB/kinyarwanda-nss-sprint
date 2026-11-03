# Read clips from the test split without downloading whole parquet files.
# Selection is deterministic, so a resumed run works on the same clips.
import random

import numpy as np
import pandas as pd

import config
from make_sample import decode_audio

SPLIT_SHARDS = {"test": ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"],
                "validation": ["data/validation-00000-of-00001.parquet"]}
SHARDS = SPLIT_SHARDS["test"]


def load_speaker_metadata(language):
    """speaker_metadata.csv with stripped speaker IDs (the raw file has trailing spaces in places)."""
    from huggingface_hub import hf_hub_download

    df = pd.read_csv(hf_hub_download(config.REPOS[language], "speaker_metadata.csv", repo_type="dataset"))
    df["speaker_id"] = df["speaker_id"].str.strip()
    return df.rename(columns={"severity_speech_impairment": "severity"})[["speaker_id", "severity"]]


def choose_rows(groups, n, seed=0):
    """Pick n rows spread over the groups, in proportion to each group's size (n=None means all rows).
    `groups` has one label per row, e.g. "RW002|picture prompt", so every speaker and prompt type is
    represented and the mix matches the full set. The seed makes the choice repeatable. Returns sorted indices."""
    if n is None or n >= len(groups):
        return list(range(len(groups)))
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    # Largest-remainder allocation: whole shares first, then the biggest fractions get the rest.
    shares = {g: n * len(rows) / len(groups) for g, rows in members.items()}
    quota = {g: int(share) for g, share in shares.items()}
    spare = n - sum(quota.values())
    for g in sorted(shares, key=lambda g: (-(shares[g] - quota[g]), g))[:spare]:
        quota[g] += 1
    rng = random.Random(seed)
    picked = []
    for g in sorted(members):
        picked += rng.sample(members[g], quota[g])
    return sorted(picked)


def _open(language, shard):
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{config.REPOS[language]}/{shard}", "rb")


def select_clips(language, n, split="test"):
    """Metadata rows (no audio) for the chosen clips of a split (test or validation). Each row gets '_shard' and '_row' for later reading."""
    import pyarrow.parquet as pq

    rows = []
    for si, shard in enumerate(SPLIT_SHARDS[split]):
        with _open(language, shard) as f:
            pf = pq.ParquetFile(f)
            meta = pf.read(columns=[c for c in pf.schema_arrow.names if c != "audio"]).to_pylist()
        for i, m in enumerate(meta):
            m["speaker_id"] = m["speaker_id"].strip()
            m["_shard"], m["_row"] = si, i
            rows.append(m)
    return [rows[i] for i in choose_rows([f"{r['speaker_id']}|{r['prompt_type']}" for r in rows], n)]


def iter_audio(language, selected, split="test"):
    """Yield (metadata row, 16 kHz mono float32 array). Reads one parquet row group at a time."""
    import pyarrow.parquet as pq

    for si, shard in enumerate(SPLIT_SHARDS[split]):
        wanted = {r["_row"]: r for r in selected if r["_shard"] == si}
        if not wanted:
            continue
        with _open(language, shard) as f:
            pf = pq.ParquetFile(f)
            starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
            for g in range(pf.num_row_groups):
                in_group = [i for i in wanted if starts[g] <= i < starts[g + 1]]
                if not in_group:
                    continue
                audio = pf.read_row_group(g, columns=["audio"]).to_pylist()
                for i in in_group:
                    yield wanted[i], decode_audio(audio[i - starts[g]]["audio"]["bytes"])
