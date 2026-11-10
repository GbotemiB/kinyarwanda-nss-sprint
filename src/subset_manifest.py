# Learning curve: a copy of the NeMo train manifest that keeps only a fixed share of the train SPEAKERS (all clips of each kept speaker),
# so no speaker is split and the dev and test sets stay unchanged. The speakers are drawn with a fixed seed; the validation manifest is
# copied unchanged. Used by experiments with `train_fraction` in experiments/finetune.yaml.
# Usage: python src/subset_manifest.py --manifests /marimo/work/nemo_ky --out /marimo/work/nemo_ky_frac25 --fraction 0.25 [--seed 0]
import argparse
import json
import math
import random
import shutil
from pathlib import Path


def read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_speakers(speakers, fraction, seed=0):
    """A sorted list of round(fraction x number of speakers) speakers (at least 1), drawn with a fixed seed."""
    assert 0 < fraction <= 1, "fraction must be in (0, 1]"
    ordered = sorted(set(speakers))
    k = max(1, round(fraction * len(ordered)))
    return sorted(random.Random(seed).sample(ordered, k))


def subset(rows, fraction, seed=0):
    keep = set(pick_speakers([r["speaker_id"] for r in rows], fraction, seed))
    return [r for r in rows if r["speaker_id"] in keep], sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", required=True, help="folder with train.json and validation.json (src/make_nemo_manifests.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = read_manifest(Path(a.manifests) / "train.json")
    kept, speakers = subset(rows, a.fraction, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.json").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + "\n", encoding="utf-8")
    shutil.copy(Path(a.manifests) / "validation.json", out / "validation.json")
    hours = sum(r["duration"] for r in kept) / 3600
    total = sum(r["duration"] for r in rows) / 3600
    print(f"kept {len(speakers)} of {len({r['speaker_id'] for r in rows})} train speakers, {len(kept)} of {len(rows)} clips, "
          f"{hours:.1f} of {total:.1f} h (fraction {a.fraction}, seed {a.seed}); wrote {out / 'train.json'}")


if __name__ == "__main__":
    main()
