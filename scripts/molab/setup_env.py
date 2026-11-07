# Install what the experiment runner needs on a fresh molab session (or any Linux GPU machine with Python 3.13 and torch preinstalled).
# torch, torchaudio and torchvision are held at the installed versions (a pip install that swaps torch could drop Blackwell support).
# Steps that worked on 7 Nov 2026: NeMo (ASR), numba-cuda for the transducer loss, transformers and data tools, wandb, pyctcdecode without
# its numpy<2 pin, the ONNX export packages, and the kenlm Python module built from a fixed commit with a conda-forge compiler (pixi).
# Usage (from the repo root): python scripts/molab/setup_env.py --work /marimo/work
import argparse
import subprocess
import sys
from importlib import metadata
from pathlib import Path

KENLM_COMMIT = "4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"  # the same fixed commit as notebooks/molab_kenlm.py


def sh(cmd):
    print("$", " ".join(cmd[:6]), "...", flush=True)
    subprocess.run(cmd, check=True)


def main(work):
    work.mkdir(parents=True, exist_ok=True)
    pins = []
    for name in ("torch", "torchaudio", "torchvision"):
        try:
            pins.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    constraints = work / "constraints.txt"
    constraints.write_text("\n".join(pins) + "\n")
    pip = [sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints)]
    sh(pip + ["Cython", "packaging", "nemo_toolkit[asr]"])
    sh(pip + ["numba-cuda[cu13]"])
    sh(pip + ["transformers>=4.45", "datasets>=3.0", "accelerate", "huggingface_hub", "jiwer", "pandas", "soundfile", "python-dotenv",
              "pyarrow", "pyyaml", "wandb", "onnx", "onnxscript", "onnxruntime", "pygtrie", "hypothesis"])
    sh(pip + ["--no-deps", "pyctcdecode"])
    kenlm = f"""
set -e
{sys.executable} -c 'import kenlm' 2>/dev/null && {{ echo 'kenlm python module already there'; exit 0; }}
export PATH="$HOME/.pixi/bin:$PATH"
command -v pixi >/dev/null || (curl -fsSL https://pixi.sh/install.sh | bash)
export PATH="$HOME/.pixi/bin:$PATH"
mkdir -p {work}/kenlm_py_env && cd {work}/kenlm_py_env
[ -f pixi.toml ] || pixi init . -c conda-forge
pixi add cxx-compiler make cmake libboost-devel zlib bzip2 xz eigen
export CMAKE_POLICY_VERSION_MINIMUM=3.5
curl -fsSL https://github.com/kpu/kenlm/archive/{KENLM_COMMIT}.tar.gz -o kenlm.tar.gz
rm -rf kenlm_src && mkdir kenlm_src && tar xzf kenlm.tar.gz -C kenlm_src --strip-components=1
cd kenlm_src
{sys.executable} -m pip install -q -c {constraints} "Cython>=3.1"
{sys.executable} -m cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp
pixi run --manifest-path ../pixi.toml {sys.executable} -m pip install -q -c {constraints} .
"""
    sh(["bash", "-c", kenlm])
    sh([sys.executable, "-c", "import torch, nemo, transformers, pyctcdecode, kenlm, onnxscript, wandb, yaml; "
        "print('setup ok | torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| nemo', nemo.__version__)"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    main(ap.parse_args().work)
