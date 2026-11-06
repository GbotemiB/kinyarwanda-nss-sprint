# Export the fine-tuned NeMo CTC model to ONNX on molab (the Mac cannot install NeMo), check it against NeMo, and upload it.
# The ONNX file goes from raw 16 kHz audio to log probabilities, so the Mac (or a device) runs it with onnxruntime alone.
# One button: clone, install NeMo and onnxruntime (torch held fixed), download best.nemo, run src/export_nemo_onnx.py on the CPU,
# upload model.onnx, labels.json and check.json to a PRIVATE Hugging Face repo. No GPU is needed.
# Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import os
    import subprocess
    import sys
    import tempfile
    import time
    from importlib import metadata
    from pathlib import Path

    return Path, metadata, mo, os, subprocess, sys, tempfile, time


@app.cell
def _(Path, os, tempfile):
    # SETTINGS
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    MODEL_HUB = "oluwagbotty/nemo-ctc-lr1e-4"       # the fine-tuned NeMo CTC model (best.nemo)
    HUB = "oluwagbotty/nemo-ctc-lr1e-4-onnx"       # PRIVATE repo for the ONNX export (the registry model nemo-ctc-onnx reads it)
    CHECK_CLIPS = "50"                              # test clips for the NeMo-against-ONNX check
    DYNAMO = False                                  # True: torch's newer exporter (try it only if the default one fails)
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BRANCH, CHECK_CLIPS, DYNAMO, HUB, MODEL_HUB, REPO, WORK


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
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read the CDLI dataset, write to your own private repo)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="Export to ONNX")
    return gh_token, go, hf_token


@app.cell
def _(HUB, MODEL_HUB, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md(f"## NeMo to ONNX on molab\nExports `{MODEL_HUB}`, checks it against NeMo on test clips, uploads to the private repo `{HUB}`.\n\n"
              "Type both tokens, then press the button once. Progress prints in the console panel."),
        hf_token, gh_token, go,
    ])
    return


@app.cell
def _(gh_token, go, hf_token, mo, os):
    mo.stop(not go.value, mo.md("Waiting for the button."))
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
    os.environ["PYTHONPATH"] = str(repo_dir / "src")  # molab's Python does not put the script's folder on the import path
    return (repo_dir,)


@app.cell
def _(WORK, metadata, repo_dir, sh, sys):
    assert repo_dir.exists()
    # Hold the installed torch builds fixed: a pip install that swaps torch could drop Blackwell (compute capability 12.0) support.
    _pins = []
    for _name in ("torch", "torchaudio", "torchvision"):
        try:
            _pins.append(f"{_name}=={metadata.version(_name)}")
        except metadata.PackageNotFoundError:
            pass
    constraints = WORK / "constraints.txt"
    constraints.write_text("\n".join(_pins) + "\n")
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "onnx", "onnxruntime", "onnxscript", "jiwer", "soundfile",
        "python-dotenv", "pandas", "datasets", "huggingface_hub", "pyarrow", "transformers>=4.45"])
    sh([sys.executable, "-c", "import nemo, onnx, onnxruntime, torch; print('nemo', nemo.__version__, '| onnxruntime', onnxruntime.__version__, '| torch', torch.__version__)"])
    return (constraints,)


@app.cell
def _(CHECK_CLIPS, DYNAMO, MODEL_HUB, WORK, constraints, os, repo_dir, sh, sys):
    assert constraints.exists()
    from huggingface_hub import hf_hub_download

    # Export on the CPU (CUDA hidden), then the check against NeMo on test clips; the script stops if the text does not match.
    weights = hf_hub_download(MODEL_HUB, "best.nemo", token=os.environ["HF_TOKEN"])
    out_dir = WORK / "nemo-ctc-onnx"
    export_seconds = sh(["env", "CUDA_VISIBLE_DEVICES=", sys.executable, "src/export_nemo_onnx.py", "--weights", weights, "--out", str(out_dir),
                         "--check_clips", CHECK_CLIPS, *(["--dynamo"] if DYNAMO else [])], cwd=str(repo_dir))
    return export_seconds, out_dir


@app.cell
def _(HUB, export_seconds, mo, os, out_dir):
    from huggingface_hub import HfApi

    # Upload to the PRIVATE repo (stop if it exists and is public).
    _api = HfApi(token=os.environ["HF_TOKEN"])
    _api.create_repo(HUB, private=True, exist_ok=True)
    assert _api.model_info(HUB).private, f"{HUB} is public: nothing was uploaded."
    for _name in ("model.onnx", "labels.json", "check.json"):
        _api.upload_file(path_or_fileobj=str(out_dir / _name), path_in_repo=_name, repo_id=HUB)
        print("uploaded", _name)
    mo.md(f"### Done in {export_seconds / 60:.0f} min\nCheck against NeMo: `{(out_dir / 'check.json').read_text()}`\n\n"
          f"Uploaded to the private repo `{HUB}`. On the Mac: `pixi run python src/cpu_benchmark.py nemo-ctc-onnx` and "
          "`pixi run python src/zero_shot.py nemo-ctc-onnx --all`.")
    return


if __name__ == "__main__":
    app.run()
