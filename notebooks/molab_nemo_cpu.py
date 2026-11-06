# On molab (the Mac cannot install NeMo), up to two jobs with one NeMo install:
#   1. Only if SCORE = True: score the Kaggle run `nemo-ctc-ft` (lr 5e-5) on validation and test with the usual scoring, on the GPU. Its best.nemo
#      is in the private Hub repo, but its result CSVs were never uploaded. The CSVs go to that Hub repo. Off by default: the numbers are known.
#   2. CPU speed and memory of the molab run `nemo-ctc-lr1e-4` (no GPU is used): src/cpu_benchmark.py with 10 and 2 threads. The rows go to its Hub repo.
# One button: clone, install NeMo (torch held fixed), download both best.nemo files, score, make the same 20-clip sample as on the Mac, benchmark.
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
    SCORE = False                            # True: also score the Kaggle run below (about 15 more minutes on the GPU)
    SCORE_RUN, SCORE_HUB = "nemo-ctc-ft", "oluwagbotty/nemo-ctc-ft"   # the Kaggle run to score
    THREADS, CLIPS = ["10", "2"], "10"       # the same as the Mac benchmark
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BRANCH, CLIPS, HUB, REPO, RUN, SCORE, SCORE_HUB, SCORE_RUN, THREADS, WORK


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
def _(HUB, RUN, SCORE, SCORE_HUB, SCORE_RUN, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md(f"## molab: CPU benchmark of `{RUN}`" + (f", after scoring `{SCORE_RUN}`" if SCORE else "") + "\n"
              + (f"It scores `best.nemo` of `{SCORE_RUN}` (from `{SCORE_HUB}`) on validation and test on the GPU, then " if SCORE else "It ")
              + f"times `{RUN}` (from `{HUB}`) on the CPU with 10 and 2 threads. About {'35' if SCORE else '20'} minutes, most of it the NeMo install.\n\n"
              "Type both tokens, then press the button once. Progress prints in the console panel (edit mode)."),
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
def _(HUB, SCORE, SCORE_HUB, WORK, nemo_ready):
    assert nemo_ready
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(HUB, "best.nemo", local_dir=str(WORK / "weights"))
    score_weights = hf_hub_download(SCORE_HUB, "best.nemo", local_dir=str(WORK / "weights_score")) if SCORE else None
    print("weights:", weights, "| to score:", score_weights)
    return score_weights, weights


@app.cell
def _(SCORE, SCORE_HUB, SCORE_RUN, repo_dir, score_weights, sh, sys):
    if SCORE:
        from huggingface_hub import HfApi as _HfApi

        # The usual scoring on the GPU: validation first, then the test split (all clips). Runs before the CPU benchmark, so the two do not compete.
        for _split in ("validation", "test"):
            sh([sys.executable, "src/zero_shot.py", "nemo-ctc-ft", "--weights", score_weights, "--label", SCORE_RUN, "--split", _split,
                "--all", "--device", "cuda"], cwd=str(repo_dir))
        _results = repo_dir / "results"
        for _path in (_results / "zero_shot" / f"{SCORE_RUN}.csv", _results / "zero_shot" / "validation" / f"{SCORE_RUN}.csv"):
            _HfApi().upload_file(path_or_fileobj=str(_path), path_in_repo=f"results/{_path.relative_to(_results)}", repo_id=SCORE_HUB)
            print("uploaded", _path.relative_to(_results), "to", SCORE_HUB)
        _lines = [l for l in (_results / "zero_shot_summary.csv").read_text().splitlines() if l.startswith(f"{SCORE_RUN},")]
        _summary = _results / f"zero_shot_summary_{SCORE_RUN}.csv"
        _summary.write_text("\n".join(_lines) + "\n")
        _HfApi().upload_file(path_or_fileobj=str(_summary), path_in_repo=f"results/{_summary.name}", repo_id=SCORE_HUB)
        print("\n".join(_lines))
    else:
        print("SCORE is False: not scoring")
    scores_uploaded = True
    return (scores_uploaded,)


@app.cell
def _(repo_dir, scores_uploaded, sh, sys, weights):
    assert weights and scores_uploaded
    # The same sample as on the Mac: 20 clips from 5 test speakers, the benchmark times the first 10. Needs the CDLI dataset (HF_TOKEN).
    sh([sys.executable, "src/make_sample.py", "ky", "20", "4"], cwd=str(repo_dir))
    sample_ready = True
    return (sample_ready,)


@app.cell
def _(CLIPS, RUN, THREADS, repo_dir, sample_ready, sh, sys, weights):
    assert sample_ready
    # The GPU is hidden on purpose (for this command only): this is a CPU measurement. Each thread count runs in its own process
    # (peak memory is per process).
    bench_seconds = sh(["env", "CUDA_VISIBLE_DEVICES=", sys.executable, "src/cpu_benchmark.py", "nemo-ctc-ft", "--weights", weights, "--label", RUN,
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
