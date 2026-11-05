# CPU speed and memory of the fine-tuned NeMo model, on molab (the Mac cannot install NeMo). No GPU is used: the model runs on the CPU.
# One button: clone, install NeMo (torch held fixed), download best.nemo from the private Hub repo, make the same 20-clip sample
# as on the Mac, run src/cpu_benchmark.py with 10 and 2 threads, and upload the result rows to the Hub repo.
# Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
# Caution: the molab CPU is a server CPU with 20 cores, faster than a budget laptop. Treat the 2-thread row as a rough stand-in only.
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
    # SETTINGS.
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    RUN = "nemo-ctc-lr1e-4"                   # the label of the rows in the CPU benchmark table
    HUB = "oluwagbotty/nemo-ctc-lr1e-4"      # private Hugging Face repo that holds best.nemo
    THREADS, CLIPS = ["10", "2"], "10"       # the same as the Mac benchmark
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BRANCH, CLIPS, HUB, REPO, RUN, THREADS, WORK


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
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read the CDLI datasets and your private repo, write to your own repo)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="Run the CPU benchmark")
    return gh_token, go, hf_token


@app.cell
def _(HUB, RUN, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md(f"## CPU benchmark of `{RUN}` on molab\n"
              f"It downloads `best.nemo` from the private repo `{HUB}` and times it on the CPU with 10 and 2 threads (about 15 minutes, "
              "most of it the NeMo install). No GPU is used.\n\nType both tokens, then press the button once. Progress prints in the console panel (edit mode)."),
        hf_token, gh_token, go,
    ])
    return


@app.cell
def _(gh_token, go, hf_token, mo, os):
    mo.stop(not go.value, mo.md("Waiting for the button."))
    mo.stop(not (hf_token.value and gh_token.value), mo.md("**Type the Hugging Face and GitHub tokens first.**"))
    os.environ["HF_TOKEN"] = hf_token.value
    os.environ["GITHUB_TOKEN"] = gh_token.value
    tokens_ready = True
    return (tokens_ready,)


@app.cell
def _(BRANCH, REPO, WORK, os, sh, tokens_ready):
    assert tokens_ready
    WORK.mkdir(parents=True, exist_ok=True)
    repo_dir = WORK / "repo"
    _url = f"https://{os.environ['GITHUB_TOKEN']}@github.com/{REPO}.git"
    if not repo_dir.exists():
        sh(["git", "clone", "-q", "-b", BRANCH, _url, str(repo_dir)])
        sh(["git", "-C", str(repo_dir), "remote", "set-url", "origin", f"https://github.com/{REPO}.git"])
    else:  # a second run in the same session: take the latest commit of the branch
        sh(["git", "-C", str(repo_dir), "fetch", "-q", _url, BRANCH])
        sh(["git", "-C", str(repo_dir), "checkout", "-q", "-B", BRANCH, "FETCH_HEAD"])
    sh(["git", "-C", str(repo_dir), "log", "--oneline", "-3"])
    # molab's Python does not put the script's folder on the import path, so `import config` fails in src/ scripts.
    os.environ["PYTHONPATH"] = str(repo_dir / "src")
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
    print("holding fixed:", _pins)
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "transformers>=4.45", "datasets>=3.0", "accelerate",
        "huggingface_hub", "jiwer", "pandas", "soundfile", "python-dotenv", "wandb"])
    return (constraints,)


@app.cell
def _(constraints, repo_dir, sh, sys):
    assert constraints.exists()
    sh([sys.executable, "-c", "import nemo, torch; import nemo.collections.asr; print('nemo', nemo.__version__, '| torch', torch.__version__)"], cwd=str(repo_dir))
    nemo_ready = True
    return (nemo_ready,)


@app.cell
def _(HUB, WORK, nemo_ready):
    assert nemo_ready
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(HUB, "best.nemo", local_dir=str(WORK / "weights"))
    print("weights:", weights)
    return (weights,)


@app.cell
def _(repo_dir, sh, sys, weights):
    assert weights
    # The same sample as on the Mac: 20 clips from 5 test speakers, the benchmark times the first 10. Needs the CDLI dataset (HF_TOKEN).
    sh([sys.executable, "src/make_sample.py", "ky", "20", "4"], cwd=str(repo_dir))
    sample_ready = True
    return (sample_ready,)


@app.cell
def _(CLIPS, RUN, THREADS, os, repo_dir, sample_ready, sh, sys, weights):
    assert sample_ready
    # The GPU is hidden on purpose: this is a CPU measurement. Each thread count runs in its own process (peak memory is per process).
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    bench_seconds = sh([sys.executable, "src/cpu_benchmark.py", "nemo-ctc-ft", "--weights", weights, "--label", RUN,
                        "--threads", *THREADS, "--clips", CLIPS], cwd=str(repo_dir))
    return (bench_seconds,)


@app.cell
def _(HUB, RUN, bench_seconds, mo, repo_dir):
    import pandas as pd
    from huggingface_hub import HfApi

    assert bench_seconds > 0
    _all = pd.read_csv(repo_dir / "results" / "cpu_benchmark.csv")
    rows = _all[_all["model"] == RUN]
    _out = repo_dir / "results" / f"cpu_benchmark_{RUN}.csv"
    rows.to_csv(_out, index=False)
    HfApi().upload_file(path_or_fileobj=str(_out), path_in_repo=f"results/{_out.name}", repo_id=HUB)
    mo.md("### Done\nThe rows are in the private repo `" + HUB + "` as `results/" + _out.name + "`.\n\n```text\n" + rows.to_string(index=False) + "\n```")
    return


if __name__ == "__main__":
    app.run()
