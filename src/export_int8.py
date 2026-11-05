# Quantise a fine-tuned w2v-BERT to dynamic int8 once and save it, so it can be loaded later without building the
# fp32 model first (lower peak memory, smaller download). The folder gets model_int8.pt (only the int8 weights, loaded
# with weights_only=True), config.json and the processor files. models.HfW2vBert loads it when it finds model_int8.pt.
# Usage: pixi run python src/export_int8.py [--src runs/w2vbert-ky-ft-3ep/best] [--dst runs/w2vbert-ky-ft-3ep/int8]
import argparse
from pathlib import Path

import torch

import config
import models


def export_int8(model, dst, processor=None):
    """Quantise `model` (fp32) and save its int8 weights as model_int8.pt in `dst`, with config.json and the
    processor files if given. Returns the quantised model."""
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    quantised = models.quantize_linear_int8(model.eval())
    torch.save(models.int8_state_dict(quantised), dst / models.INT8_FILE)
    quantised.config.save_pretrained(str(dst))
    if processor is not None:
        processor.save_pretrained(str(dst))
    return quantised


def file_mb(path):
    return round(Path(path).stat().st_size / 1e6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(config.RUNS_DIR / "w2vbert-ky-ft-3ep" / "best"))
    ap.add_argument("--dst", default=str(config.RUNS_DIR / "w2vbert-ky-ft-3ep" / "int8"))
    a = ap.parse_args()

    from transformers import AutoModelForCTC, AutoProcessor

    model = AutoModelForCTC.from_pretrained(a.src)
    fp32_mb = round(models.weights_size_mb(model))
    export_int8(model, a.dst, AutoProcessor.from_pretrained(a.src))
    saved = Path(a.dst) / models.INT8_FILE
    print(f"fp32 weights {fp32_mb} MB -> {saved} {file_mb(saved)} MB on disk "
          f"({round(file_mb(saved) / fp32_mb * 100)}% of fp32)")
