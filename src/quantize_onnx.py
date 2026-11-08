# int8 version of an exported NeMo CTC ONNX model (src/export_nemo_onnx.py), for phones and cheap laptops.
# Dynamic quantisation of the matrix multiplications only (weights stored as int8, activations quantised on the fly). Convolutions stay
# fp32: onnxruntime has no CPU kernel for int8 convolutions (ConvInteger) on every platform, which is why the w2v-BERT int8 ONNX failed
# on the Mac. The result is one file, model.int8.onnx (no separate weights file), next to labels.json.
# Accuracy and speed against fp32: score both with src/zero_shot.py and compare with src/compare_runs.py.
# Usage: pixi run python src/quantize_onnx.py oluwagbotty/nemo-ctc-ky-ft-10ep-onnx [--upload]
import argparse
import shutil
from pathlib import Path

import config

INT8_NAME = "model.int8.onnx"


def quantize(src_dir, out_dir):
    """Write out_dir/model.int8.onnx and copy labels.json. Returns (fp32 MB, int8 MB)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_dir, out_dir = Path(src_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src_dir / "model.onnx"), str(out_dir / INT8_NAME), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
    shutil.copy(src_dir / "labels.json", out_dir / "labels.json")
    fp32_mb = sum(f.stat().st_size for f in src_dir.glob("model.onnx*")) / 1e6
    return round(fp32_mb), round((out_dir / INT8_NAME).stat().st_size / 1e6)


def op_types(path):
    import onnx

    return {node.op_type for node in onnx.load(str(path), load_external_data=False).graph.node}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="Hugging Face repo of the fp32 ONNX export (model.onnx, model.onnx.data, labels.json)")
    ap.add_argument("--out", default=None, help="output folder (default runs/<repo name>-int8)")
    ap.add_argument("--upload", action="store_true", help="add model.int8.onnx to the same Hub repo")
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    out = Path(a.out or config.RUNS_DIR / f"{a.repo.split('/')[-1]}-int8")
    # Real files, not the Hugging Face cache: onnx refuses an external weights file that is a symbolic link.
    src = snapshot_download(a.repo, allow_patterns=["model.onnx", "model.onnx.data", "labels.json"], local_dir=out / "fp32",
                            token=config.get_secret("HF_TOKEN"))
    fp32_mb, int8_mb = quantize(src, out)
    ops = op_types(out / INT8_NAME)
    assert "ConvInteger" not in ops, "int8 convolutions found: they do not run on every CPU"
    print(f"{a.repo}: fp32 {fp32_mb} MB -> int8 {int8_mb} MB ({100 * (1 - int8_mb / fp32_mb):.0f}% smaller), "
          f"int8 ops: {sorted(o for o in ops if 'Integer' in o or 'Quant' in o)}. Wrote {out / INT8_NAME}")
    if a.upload:
        HfApi().upload_file(path_or_fileobj=str(out / INT8_NAME), path_in_repo=INT8_NAME, repo_id=a.repo,
                            commit_message="int8 version (dynamic quantisation of the matrix multiplications, src/quantize_onnx.py)")
        print("uploaded", INT8_NAME, "to", a.repo)


if __name__ == "__main__":
    main()
