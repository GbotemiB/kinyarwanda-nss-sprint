# Converts the public everyday phrase lists (app/phrases/<language>_everyday.csv, Wikivoyage, CC BY-SA) to the JSON the browser app
# loads: web/data/phrases-<language>.json. Never includes the CDLI sentences (data/phrases/, dataset transcripts).
# Usage: pixi run python web/build_phrases.py
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data"


def build(language):
    frame = pd.read_csv(ROOT / "app" / "phrases" / f"{language}_everyday.csv").fillna("")
    rows = [{"phrase": r["phrase"], "meaning": r["meaning"], "topic": r["topic"]} for _, r in frame.iterrows()]
    path = OUT / f"phrases-{language}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path, len(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("ky", "en"):
        path, n = build(lang)
        print(f"{path}: {n} phrases")
