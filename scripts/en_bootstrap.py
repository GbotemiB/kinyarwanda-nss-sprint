# Speaker-bootstrap intervals for the Rwandan English runs of the 10-epoch protocol (seed 42), plain normaliser as on CDLI's English card.
# Same method as src/compare_runs.py: resample the 9 test speakers, then clips within each, 2,000 times, paired on the same clips.
# Writes results/analysis/en_finetune_bootstrap_10ep.csv (tuned minus baseline, pooled WER and CER, per-utterance WER; all clips and
# picture-description clips only).
# Usage: pixi run python scripts/en_bootstrap.py
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compare_runs  # noqa: E402
import scoring  # noqa: E402

RUNS = ROOT / "results" / "zero_shot_en"
PAIRS = [
    ("whisper-small-ug-en-ft-10ep", "whisper-en-cdli"),
    ("whisper-small-en-ft-10ep", "whisper-en-cdli"),
    ("parakeet-ctc-en-ft-10ep", "whisper-en-cdli"),
    ("fastconformer-ctc-en-ft-10ep", "whisper-en-cdli"),
    ("parakeet-ctc-en-ft-10ep-lm-mix", "whisper-en-cdli"),
    ("fastconformer-ctc-en-ft-10ep-lm-mix", "whisper-en-cdli"),
    ("whisper-small-ug-en-ft-10ep", "whisper-small-en-ft-10ep"),
    ("parakeet-ctc-en-ft-10ep", "fastconformer-ctc-en-ft-10ep"),
    ("parakeet-ctc-en-ft-10ep-lm-mix", "whisper-small-ug-en-ft-10ep"),
    ("parakeet-ctc-en-ft-10ep-lm-mix", "parakeet-ctc-en-ft-10ep"),
    ("parakeet-ctc-en-ft-10ep-lm-cv", "parakeet-ctc-en-ft-10ep"),
    ("fastconformer-ctc-en-ft-10ep-lm-mix", "fastconformer-ctc-en-ft-10ep"),
    ("fastconformer-ctc-en-ft-10ep-lm-cv", "fastconformer-ctc-en-ft-10ep"),
    ("fastconformer-ctc-en-ft-10ep-noise", "fastconformer-ctc-en-ft-10ep"),
]


def fmt(d):
    return f"{d['change']:+.1f} ({d['low']:+.1f} to {d['high']:+.1f})"


def changes(b, t):
    out = {}
    for key, level in (("WER", "word"), ("CER", "char")):
        be, bl = compare_runs.clip_errors(b["ref_n"], b["pred_n"], level)
        te, tl = compare_runs.clip_errors(t["ref_n"], t["pred_n"], level)
        out[key] = fmt(compare_runs.bootstrap_change(b["speaker_id"], be, bl, te, tl))
    ones = np.ones(len(b))
    out["utt_WER"] = fmt(compare_runs.bootstrap_change(b["speaker_id"], b["utt_wer"].to_numpy(), ones, t["utt_wer"].to_numpy(), ones))
    return out


rows = []
for tuned, base in PAIRS:
    b, t = compare_runs.load_pair(RUNS / f"{base}.csv", RUNS / f"{tuned}.csv")
    b, t = scoring.prepare(b), scoring.prepare(t)
    for clips, keep in (("all", None), ("picture", "picture")):
        bb, tt = (b, t) if keep is None else (b[b["prompt_type"].str.contains(keep)].reset_index(drop=True),
                                              t[t["prompt_type"].str.contains(keep)].reset_index(drop=True))
        rows.append({"tuned minus baseline": f"{tuned} - {base}", **changes(bb, tt), "clips": clips, "n": len(bb)})
        print(rows[-1], flush=True)

out = ROOT / "results" / "analysis" / "en_finetune_bootstrap_10ep.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
