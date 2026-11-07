# Rebuild summary rows from per-clip result CSVs (the CSVs are the source of truth; the summary table is derived from them).
# Rows of runs found in the folder are recomputed with the usual scoring; rows of other runs stay as they are. The device and peak memory
# of a run are kept from its old row (they cannot be recovered from the per-clip file).
# Usage: pixi run python src/rebuild_summary.py --language en [--folder results/zero_shot_en] [--summary results/zero_shot_en_summary.csv]
import argparse
from pathlib import Path

import pandas as pd

import data
import scoring
import zero_shot


def rows_from_folder(folder, language):
    """One summary row per per-clip CSV: <folder>/<run>.csv is the test split, <folder>/validation/<run>.csv the dev split."""
    speakers = data.load_speaker_metadata(language)
    rows = []
    for split, sub in (("test", Path(folder)), ("validation", Path(folder) / "validation")):
        for path in sorted(sub.glob("*.csv")):
            df = scoring.prepare(pd.read_csv(path, keep_default_na=False)).merge(speakers, on="speaker_id", how="left")
            rows.append(zero_shot.make_summary(path.stem, df, scoring.by_prompt_type(df), None, None, split))
    return pd.DataFrame(rows)


def merge(old, new):
    """new rows replace old rows of the same (model, split, clips); device and peak memory are carried over from the old row."""
    if old is None or old.empty:
        return new.reset_index(drop=True)
    old = old.copy()
    old["split"] = old["split"].fillna("test") if "split" in old else "test"
    key = ["model", "split", "clips"]
    carried = old[key + [c for c in ("device", "peak_memory_gb") if c in old]]
    new = new.drop(columns=[c for c in ("device", "peak_memory_gb") if c in new]).merge(carried, on=key, how="left")
    kept = old.merge(new[key], on=key, how="left", indicator=True)
    kept = kept[kept["_merge"] == "left_only"].drop(columns="_merge")
    return pd.concat([kept, new], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--language", choices=["ky", "en"], required=True)
    ap.add_argument("--folder", default=None, help="per-clip folder (default: results/zero_shot or results/zero_shot_en)")
    ap.add_argument("--summary", default=None, help="summary CSV to update (default: the language's summary)")
    a = ap.parse_args()
    out_dir, summary_csv = zero_shot.output_paths(a.language)
    folder, summary = Path(a.folder or out_dir), Path(a.summary or summary_csv)
    old = pd.read_csv(summary) if summary.exists() else None
    merged = merge(old, rows_from_folder(folder, a.language))
    merged.to_csv(summary, index=False)
    print(f"{summary}: {len(merged)} rows ({0 if old is None else len(old)} before)")
