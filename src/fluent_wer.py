# WER against "fluent" text: the written stutter repetitions removed ("mu mu mu gihe" -> "mu gihe", "nyo nyohereza" -> "nyohereza"),
# with the tested rule of src/phrase_match.py (short real words such as "mu" are kept). Three scores per system, CDLI-style normaliser:
#   verbatim     : the reference as written (the usual number)
#   fluent_ref   : repetitions removed from the reference only (a model that writes what the person meant scores well here)
#   fluent_both  : repetitions removed from both texts (what a user of an app that shows fluent text would see)
# This is a second view next to the verbatim WER, not a replacement, and it is not comparable with CDLI's numbers.
# Usage: pixi run python src/fluent_wer.py --csvs results/zero_shot/nemo-ctc-lr1e-4-lm-mix.csv results/zero_shot/w2vbert-ky-ft-3ep.csv
import argparse
from pathlib import Path

import jiwer
import pandas as pd

import config
import phrase_match
import results_store
import scoring

OUT_DIR = config.RESULTS_DIR / "analysis"


def fluent_cdli(text):
    """Repetitions removed, then the CDLI-style normaliser."""
    return scoring.normalise_cdli(phrase_match.fluent(text))


def pooled(refs, hyps):
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return round(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]) * 100, 1)


def scores(df):
    """Verbatim, fluent-reference and both-fluent pooled WER for one per-clip frame."""
    ref_v, hyp_v = list(df["reference"].map(scoring.normalise_cdli)), list(df["prediction"].map(scoring.normalise_cdli))
    ref_f, hyp_f = list(df["reference"].map(fluent_cdli)), list(df["prediction"].map(fluent_cdli))
    return {"verbatim": pooled(ref_v, hyp_v), "fluent_ref": pooled(ref_f, hyp_v), "fluent_both": pooled(ref_f, hyp_f)}


def main(a):
    rows = []
    for path in a.csvs:
        df = pd.read_csv(results_store.local_csv(path), keep_default_na=False)
        row = {"system": Path(path).stem, **scores(df)}
        for kind, g in df.groupby("prompt_type"):
            row.update({f"{k}_{kind.split()[0]}": v for k, v in scores(g).items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    print("Pooled WER, CDLI-style normaliser (verbatim = usual; fluent = written stutter repetitions removed):\n" + out.to_string(index=False))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / f"{a.label}_fluent_wer.csv", index=False)
    print(f"\nSaved {OUT_DIR / (a.label + '_fluent_wer.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--label", default="test")
    main(ap.parse_args())
