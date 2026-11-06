# Smoke test on molab (marimo cloud notebooks) with the Blackwell GPU: does our pipeline run here?
# Stage 1 (button 1): clone the private repo, install the requirements without changing torch, check the GPU, score 20 test
#   clips with Whisper small. This needs no NeMo.
# Stage 2 (button 2, after stage 1): install NeMo with torch held fixed, then run the same tiny NeMo fine-tune as the Kaggle smoke test.
# Tokens are typed into masked boxes. They are not saved in this file, and they are hidden from the printed output.
# Nothing here uploads anything. molab files may not survive a restart, so copy any result you want to keep.
import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell
def _():
    import csv
    import marimo as mo
    import os
    import subprocess
    import sys
    import tempfile
    import time
    from importlib import metadata
    from pathlib import Path

    return Path, csv, metadata, mo, os, subprocess, sys, tempfile, time


@app.cell
def _(Path, os, tempfile):
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BRANCH, REPO, WORK


@app.cell
def _(os, subprocess, time):
    def sh(cmd, cwd=None):
        """Run a command, print its output as it arrives (tokens are hidden) and fail loudly. Returns the seconds it took."""
        secrets = [os.environ[k] for k in ("HF_TOKEN", "GITHUB_TOKEN") if k in os.environ and os.environ[k]]
        start = time.time()
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            for secret in secrets:
                line = line.replace(secret, "<token>")
            print(line, end="", flush=True)
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"command failed with exit code {code}: {' '.join(cmd[:2])}")
        return time.time() - start

    return (sh,)


@app.cell
def _(mo):
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read access to the CDLI datasets)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="1. Run the smoke test (Whisper small, 20 clips)")
    go_nemo = mo.ui.run_button(label="2. Run the NeMo smoke test (after 1 has passed)")
    return gh_token, go, go_nemo, hf_token


@app.cell
def _(gh_token, go, go_nemo, hf_token, mo):
    mo.vstack([
        mo.md("## Smoke test on molab\nType both tokens, then press button 1. Press button 2 only after button 1 has passed. "
              "Progress prints in the console panel below the notebook."),
        hf_token, gh_token, go, go_nemo,
    ])
    return


@app.cell
def _(gh_token, go, hf_token, mo, os):
    mo.stop(not go.value, mo.md("Waiting for button 1."))
    mo.stop(not (hf_token.value and gh_token.value), mo.md("**Type both tokens first.**"))
    os.environ["HF_TOKEN"] = hf_token.value
    os.environ["GITHUB_TOKEN"] = gh_token.value
    tokens_ready = True
    return (tokens_ready,)


@app.cell
def _(BRANCH, REPO, WORK, os, sh, time, tokens_ready):
    assert tokens_ready
    WORK.mkdir(parents=True, exist_ok=True)
    repo_dir = WORK / "repo"
    _url = f"https://{os.environ['GITHUB_TOKEN']}@github.com/{REPO}.git"
    if repo_dir.exists() and not (repo_dir / ".git").exists():
        # A folder without .git (an interrupted clone, or files that molab restored without it): git fetch fails there. Keep the
        # folder (it may hold outputs), move it out of the way and clone again.
        _aside = repo_dir.with_name(f"repo_no_git_{int(time.time())}")
        repo_dir.rename(_aside)
        print(f"{repo_dir} had no .git folder, moved it to {_aside}")
    if not repo_dir.exists():
        sh(["git", "clone", "-q", "-b", BRANCH, _url, str(repo_dir)])
        sh(["git", "-C", str(repo_dir), "remote", "set-url", "origin", f"https://github.com/{REPO}.git"])
    else:  # a second run in the same session: take the latest commit of the branch
        sh(["git", "-C", str(repo_dir), "fetch", "-q", _url, BRANCH])
        sh(["git", "-C", str(repo_dir), "checkout", "-q", "-B", BRANCH, "FETCH_HEAD"])
    sh(["git", "-C", str(repo_dir), "log", "--oneline", "-3"])
    # molab's Python does not put the script's folder on the import path, so `import config` fails in src/ scripts.
    # Every child process started by sh() inherits this.
    os.environ["PYTHONPATH"] = str(repo_dir / "src")
    return (repo_dir,)


@app.cell
def _(WORK, metadata, repo_dir, sh, sys):
    assert repo_dir.exists()  # the clone must have run: this cell stays behind the button 1 gate through repo_dir
    # Hold the installed torch builds fixed: a pip install that swaps torch could drop Blackwell (compute capability 12.0) support.
    _pins = []
    for _name in ("torch", "torchaudio", "torchvision"):
        try:
            _pins.append(f"{_name}=={metadata.version(_name)}")
        except metadata.PackageNotFoundError:
            pass
    constraints = WORK / "constraints.txt"
    constraints.write_text("\n".join(_pins) + "\n")
    print("holding fixed:", _pins)
    # Only what zero_shot.py and the fine-tune scripts import. requirements.txt also has onnxruntime and sherpa-onnx, which these
    # scripts do not need here and which may have no wheel for this Python (3.13).
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "transformers>=4.45", "datasets>=3.0", "accelerate",
        "huggingface_hub", "jiwer", "pandas", "soundfile", "python-dotenv", "wandb"])
    return (constraints,)


@app.cell
def _(constraints, repo_dir, sh, sys):
    assert constraints.exists()
    _code = (
        "import time, torch\n"
        "assert torch.cuda.is_available(), 'no GPU'\n"
        "p = torch.cuda.get_device_properties(0)\n"
        "print(torch.__version__, p.name, f'{p.total_memory / 1e9:.0f} GB', f'compute {p.major}.{p.minor}')\n"
        "a = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)\n"
        "torch.cuda.synchronize(); t = time.time()\n"
        "for _ in range(20): b = a @ a\n"
        "torch.cuda.synchronize(); s = time.time() - t\n"
        "assert torch.isfinite(b).all()\n"
        "print(f'fp16 matmul check passed: {20 * 2 * 8192 ** 3 / s / 1e12:.0f} TFLOPS')\n"
    )
    gpu_seconds = sh([sys.executable, "-c", _code], cwd=str(repo_dir))
    return (gpu_seconds,)


@app.cell
def _(gpu_seconds, repo_dir, sh, sys):
    assert gpu_seconds > 0
    # The same scoring as every other model. Whisper small needs no NeMo. The first run downloads data and the model.
    smoke_seconds = sh([sys.executable, "src/zero_shot.py", "whisper-small-cdli", "--n", "20", "--device", "cuda"], cwd=str(repo_dir))
    return (smoke_seconds,)


@app.cell
def _(csv, gpu_seconds, mo, repo_dir, smoke_seconds):
    _rows = list(csv.DictReader(open(repo_dir / "results" / "zero_shot_summary.csv")))
    _row = [r for r in _rows if r["model"].startswith("whisper-small-cdli")][-1]
    _keys = ["model", "split", "clips", "WER_cdli", "CER_cdli", "utt_WER_cdli", "median_s_per_clip", "peak_memory_gb", "device"]
    mo.md("### Stage 1 passed\n"
          f"GPU check {gpu_seconds:.0f} s, Whisper small scoring (download included) {smoke_seconds:.0f} s.\n\n"
          "| " + " | ".join(_keys) + " |\n|" + "---|" * len(_keys) + "\n| " + " | ".join(_row[k] for k in _keys) + " |\n\n"
          "Only 20 clips, so the WER means nothing: it shows that the pipeline runs. Now press button 2.")
    return


@app.cell
def _(constraints, go_nemo, mo, repo_dir, sh, smoke_seconds, sys):
    mo.stop(not go_nemo.value, mo.md("Waiting for button 2."))
    assert smoke_seconds > 0  # stage 1 must have run in this session
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "jiwer", "soundfile", "python-dotenv", "pandas", "datasets",
        "huggingface_hub", "wandb"])
    sh([sys.executable, "-c", "import nemo, torch; import nemo.collections.asr; assert torch.cuda.is_available(); "
        "x = torch.randn(1024, 1024, device='cuda'); assert torch.isfinite(x @ x).all(); "
        "print('nemo', nemo.__version__, '| torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))"], cwd=str(repo_dir))
    nemo_ready = True
    return (nemo_ready,)


@app.cell
def _(WORK, nemo_ready, repo_dir, sh, sys):
    assert nemo_ready
    nemo_data = WORK / "nemo_smoke"
    sh([sys.executable, "src/make_nemo_manifests.py", "--out", str(nemo_data), "--splits", "train", "validation", "--smoke", "--max_clips", "64"],
       cwd=str(repo_dir))
    return (nemo_data,)


@app.cell
def _(nemo_data, repo_dir, sh, sys):
    # The same tiny run as the Kaggle smoke test (20 steps, batch 4), on one GPU.
    train_seconds = sh([sys.executable, "-u", "src/finetune_nemo.py", "--run_name", "smoke-nemo-molab", "--manifests", str(nemo_data),
                        "--max_steps", "20", "--epochs", "1", "--batch", "4", "--accum", "1", "--workers", "4", "--no-progress_bar"],
                       cwd=str(repo_dir))
    return (train_seconds,)


@app.cell
def _(repo_dir, sh, sys, train_seconds):
    assert train_seconds > 0
    _best = repo_dir / "runs" / "smoke-nemo-molab" / "best.nemo"
    assert _best.exists(), f"no best.nemo at {_best}"
    score_seconds = sh([sys.executable, "src/zero_shot.py", "nemo-ctc-ft", "--weights", str(_best), "--label", "smoke-nemo-molab",
                        "--split", "validation", "--n", "20", "--device", "cuda"], cwd=str(repo_dir))
    return (score_seconds,)


@app.cell
def _(mo, score_seconds, train_seconds):
    mo.md(f"### Stage 2 passed\nNeMo smoke fine-tune {train_seconds:.0f} s (20 steps, loading included), scoring {score_seconds:.0f} s. "
          "The Kaggle smoke run on a T4 is the reference: the same 20 steps there took under a minute of training. "
          "If both stages passed, molab can run the full NeMo job and the larger models.")
    return


if __name__ == "__main__":
    app.run()
