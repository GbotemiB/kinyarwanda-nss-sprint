# Read clips from the test split without downloading whole parquet files.
# Selection is deterministic, so a resumed run works on the same clips.
import math

import numpy as np
import pandas as pd

import config
from make_sample import decode_audio, pick_rows

SHARDS = ["data/test-00000-of-00002.parquet", "data/test-00001-of-00002.parquet"]


def load_speaker_metadata(language):
    """speaker_metadata.csv with stripped speaker IDs (the raw file has trailing spaces in places)."""
    from huggingface_hub import hf_hub_download

    df = pd.read_csv(hf_hub_download(config.REPOS[language], "speaker_metadata.csv", repo_type="dataset"))
    df["speaker_id"] = df["speaker_id"].str.strip()
    return df.rename(columns={"severity_speech_impairment": "severity"})[["speaker_id", "severity"]]


def choose_rows(speaker_ids, n):
    """Pick n rows spread over the speakers (n=None means all rows). Returns sorted indices."""
    if n is None or n >= len(speaker_ids):
        return list(range(len(speaker_ids)))
    per_speaker = math.ceil(n / len(set(speaker_ids)))
    return pick_rows(speaker_ids, n, per_speaker)


def _open(language, shard):
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{config.REPOS[language]}/{shard}", "rb")


def select_clips(language, n):
    """Metadata rows (no audio) for the chosen clips. Each row gets '_shard' and '_row' for later reading."""
    import pyarrow.parquet as pq

    rows = []
    for si, shard in enumerate(SHARDS):
        with _open(language, shard) as f:
            pf = pq.ParquetFile(f)
            meta = pf.read(columns=[c for c in pf.schema_arrow.names if c != "audio"]).to_pylist()
        for i, m in enumerate(meta):
            m["speaker_id"] = m["speaker_id"].strip()
            m["_shard"], m["_row"] = si, i
            rows.append(m)
    return [rows[i] for i in choose_rows([r["speaker_id"] for r in rows], n)]


def iter_audio(language, selected):
    """Yield (metadata row, 16 kHz mono float32 array). Reads one parquet row group at a time."""
    import pyarrow.parquet as pq

    for si, shard in enumerate(SHARDS):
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
