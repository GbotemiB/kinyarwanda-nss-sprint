# NeMo Conformer fine-tune on molab (marimo cloud notebook, one Blackwell GPU): CTC or RNN-T (transducer), full run or smoke test.
# MODEL_TYPE and SMOKE are in the settings cell. Run with SMOKE = True first (20 steps, 64 clips, about 25 minutes, mostly the install),
# then set SMOKE = False for the real run.
# One button runs everything: clone, install (torch held fixed), export data, train, upload best.nemo, score validation and test.
# Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
# Same recipe as notebooks/kaggle_nemo_unattended.ipynb except: one GPU, batch 16 with no accumulation, a new learning rate, a new RUN name.
# molab files may not survive a restart, so best.nemo and the result CSVs are uploaded to the private Hub repo.
# Progress prints in the console panel (edit mode): [train] lines, [validation] lines with val_wer, and wandb logs the same numbers.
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
    # SETTINGS. A new experiment needs a new RUN name (it names the results, the checkpoint folder and the wandb run).
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    SMOKE = True                             # True: 64 clips per split, 20 training steps, 20 scored clips. False: the real run
    MODEL_TYPE = "rnnt"                      # "ctc" (Conformer-CTC) or "rnnt" (Conformer-Transducer)
    RUN = f"nemo-{MODEL_TYPE}-lr1e-4"
    HUB = f"oluwagbotty/nemo-{MODEL_TYPE}-lr1e-4"   # private Hugging Face repo for best.nemo, summary.json and the result CSVs
    LR = "1e-4"                              # the Kaggle CTC baseline run used 5e-5
    EPOCHS, BATCH, ACCUM, WORKERS = 6, 16, 1, 8     # effective batch 16, same as the Kaggle run
    VAL_CHECK_STEPS, PATIENCE = 240, 6       # one GPU, 721 batches per epoch: 3 validations per epoch
    TIME_LIMIT_HOURS = 5                     # hard stop for training
    USE_WANDB = True                         # needs the wandb key (numbers only are logged)
    if SMOKE:  # the same notebook as a tiny run, with its own names so it cannot touch a real run
        RUN, HUB, TIME_LIMIT_HOURS, USE_WANDB = f"smoke-nemo-{MODEL_TYPE}-molab", f"oluwagbotty/nemo-{MODEL_TYPE}-smoke", 1, False
        DATA_NAME, EXPORT_FLAGS, SCORE_FLAGS = "nemo_smoke", ["--smoke", "--max_clips", "64"], ["--n", "20"]
        TRAIN_ARGS = ["--max_steps", "20", "--epochs", "1", "--lr", LR, "--batch", "4", "--accum", "1", "--workers", "4"]
    else:
        DATA_NAME, EXPORT_FLAGS, SCORE_FLAGS = "nemo_data", [], ["--all"]
        TRAIN_ARGS = ["--epochs", str(EPOCHS), "--lr", LR, "--batch", str(BATCH), "--accum", str(ACCUM), "--workers", str(WORKERS),
                      "--val_check_steps", str(VAL_CHECK_STEPS), "--patience", str(PATIENCE)]
    WANDB_ENTITY = "ebolarin-carnegie-mellon-university"   # project: kinyarwanda-nss-sprint
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BATCH, ACCUM, BRANCH, DATA_NAME, EPOCHS, EXPORT_FLAGS, HUB, LR, MODEL_TYPE, REPO, RUN, SCORE_FLAGS, SMOKE, TIME_LIMIT_HOURS, TRAIN_ARGS, USE_WANDB, WANDB_ENTITY, WORK


@app.cell
def _(os, subprocess, time):
    def sh(cmd, cwd=None):
        """Run a command, print its output as it arrives (tokens are hidden) and fail loudly. Returns the seconds it took."""
        secrets = [os.environ[k] for k in ("HF_TOKEN", "GITHUB_TOKEN", "WANDB_API_KEY") if k in os.environ and os.environ[k]]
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
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read the CDLI datasets, WRITE to your own repo)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    wandb_key = mo.ui.text(kind="password", label="Weights and Biases API key", full_width=True)
    go = mo.ui.run_button(label="Run the full NeMo fine-tune")
    return gh_token, go, hf_token, wandb_key


@app.cell
def _(BATCH, ACCUM, EPOCHS, HUB, LR, MODEL_TYPE, RUN, SMOKE, TIME_LIMIT_HOURS, gh_token, go, hf_token, mo, wandb_key):
    mo.vstack([
        mo.md(f"## NeMo {MODEL_TYPE} fine-tune on molab: run `{RUN}`" + (" (SMOKE TEST)" if SMOKE else "") + "\n"
              f"Learning rate {LR}, {EPOCHS} epochs, batch {BATCH} x {ACCUM}, limit {TIME_LIMIT_HOURS} h, results go to the private repo `{HUB}`. "
              + ("Smoke: 20 steps on 64 clips, the numbers mean nothing.\n\n" if SMOKE else "\n\n")
              + "Type the tokens (the wandb key is only needed when wandb is on, which is not the case for a smoke test), then press the button once. "
              "Progress prints in the console panel (edit mode). It uses GPU time for the whole run, so press it only when you mean it."),
        hf_token, gh_token, wandb_key, go,
    ])
    return


@app.cell
def _(USE_WANDB, gh_token, go, hf_token, mo, os, wandb_key):
    mo.stop(not go.value, mo.md("Waiting for the button."))
    mo.stop(not (hf_token.value and gh_token.value), mo.md("**Type the Hugging Face and GitHub tokens first.**"))
    mo.stop(USE_WANDB and not wandb_key.value, mo.md("**Type the wandb key, or set USE_WANDB = False.**"))
    os.environ["HF_TOKEN"] = hf_token.value
    os.environ["GITHUB_TOKEN"] = gh_token.value
    if USE_WANDB:
        os.environ["WANDB_API_KEY"] = wandb_key.value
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
def _(MODEL_TYPE, WORK, metadata, repo_dir, sh, sys):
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
    if MODEL_TYPE == "rnnt":
        # The RNN-T loss compiles GPU kernels with numba, which needs libnvvm (CUDA 13 here). molab has no CUDA toolkit, so the first
        # training step failed with "libNVVM cannot be found". The cu13 extra of numba-cuda brings the library as pip packages.
        sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "numba-cuda[cu13]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "transformers>=4.45", "datasets>=3.0", "accelerate",
        "huggingface_hub", "jiwer", "pandas", "soundfile", "python-dotenv", "wandb"])
    return (constraints,)


@app.cell
def _(MODEL_TYPE, constraints, os, repo_dir, sh, sys):
    assert constraints.exists()
    sh([sys.executable, "-c", "import nemo, torch; import nemo.collections.asr; assert torch.cuda.is_available(), 'no GPU'; "
        "x = torch.randn(1024, 1024, device='cuda'); assert torch.isfinite(x @ x).all(); "
        "print('nemo', nemo.__version__, '| torch', torch.__version__, '|', torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))"],
       cwd=str(repo_dir))
    if MODEL_TYPE == "rnnt":
        # Fail now, in seconds, if the RNN-T loss cannot run (before the data export and the training).
        try:
            sh([sys.executable, "src/check_rnnt_loss.py"], cwd=str(repo_dir))
        except RuntimeError:
            # Plan B: point numba at the libnvvm and libdevice files that the pip packages brought, then check again.
            _found = dict(line.split("=", 1) for line in
                          os.popen(f"{sys.executable} {repo_dir}/src/check_rnnt_loss.py --find").read().split("\n") if "=" in line)
            print("check failed, trying with", _found)
            assert _found, "no libnvvm found in the Python packages: use Kaggle or Colab for the RNN-T run"
            os.environ.update(_found)
            sh([sys.executable, "src/check_rnnt_loss.py"], cwd=str(repo_dir))
    gpu_ready = True
    return (gpu_ready,)


@app.cell
def _(DATA_NAME, EXPORT_FLAGS, WORK, gpu_ready, repo_dir, sh, sys):
    assert gpu_ready
    # About 7 GB of parquet files are downloaded and about 6 GB of wav files written. Resumable.
    nemo_data = WORK / DATA_NAME
    sh([sys.executable, "src/make_nemo_manifests.py", "--out", str(nemo_data), "--splits", "train", "validation", *EXPORT_FLAGS], cwd=str(repo_dir))
    return (nemo_data,)


@app.cell
def _(MODEL_TYPE, RUN, TIME_LIMIT_HOURS, TRAIN_ARGS, USE_WANDB, WANDB_ENTITY, nemo_data, repo_dir, sh, sys):
    # `timeout` stops training if it runs longer than the limit. A stop or a crash is printed and the next cell still tries to
    # build best.nemo from the best checkpoint so far. Batch-norm statistics stay frozen (the default).
    _cmd = ["timeout", "-k", "120", f"{int(TIME_LIMIT_HOURS * 60)}m", sys.executable, "-u", "src/finetune_nemo.py", "--model_type", MODEL_TYPE,
            "--run_name", RUN, "--manifests", str(nemo_data), *TRAIN_ARGS, "--no-progress_bar"]
    if USE_WANDB:
        _cmd += ["--wandb", "--wandb_entity", WANDB_ENTITY]
    try:
        train_seconds = sh(_cmd, cwd=str(repo_dir))
    except RuntimeError as error:
        print(f"TRAINING STOPPED EARLY: {error}")
        train_seconds = -1.0
    return (train_seconds,)


@app.cell
def _(MODEL_TYPE, RUN, repo_dir, sh, sys, train_seconds):
    run_dir = repo_dir / "runs" / RUN
    best_nemo = run_dir / "best.nemo"
    if not best_nemo.exists():  # training stopped before it could write best.nemo
        print("best.nemo is missing, exporting it from the best checkpoint")
        sh([sys.executable, "src/finetune_nemo.py", "--model_type", MODEL_TYPE, "--run_name", RUN, "--export_best"], cwd=str(repo_dir))
    assert best_nemo.exists(), "no best.nemo: see the training log above"
    print(f"best.nemo ready ({best_nemo.stat().st_size / 1e6:.0f} MB), training took {train_seconds / 60:.0f} min" if train_seconds > 0
          else "best.nemo ready (training did not finish cleanly)")
    return best_nemo, run_dir


@app.cell
def _(HUB, best_nemo, run_dir):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(HUB, private=True, exist_ok=True)
    for _name in ("best.nemo", "summary.json"):
        if (run_dir / _name).exists():
            api.upload_file(path_or_fileobj=str(run_dir / _name), path_in_repo=_name, repo_id=HUB)
            print("uploaded", _name, "to", HUB)
    model_uploaded = best_nemo.exists()
    return HfApi, api, model_uploaded


@app.cell
def _(MODEL_TYPE, RUN, SCORE_FLAGS, best_nemo, model_uploaded, repo_dir, sh, sys):
    assert model_uploaded
    # The same scoring as every other model: validation first, then the test split (all clips).
    score_seconds = 0.0
    for _split in ("validation", "test"):
        score_seconds += sh([sys.executable, "src/zero_shot.py", f"nemo-{MODEL_TYPE}-ft", "--weights", str(best_nemo), "--label", RUN,
                             "--split", _split, *SCORE_FLAGS, "--device", "cuda"], cwd=str(repo_dir))
    return (score_seconds,)


@app.cell
def _(HUB, RUN, api, repo_dir, score_seconds):
    assert score_seconds > 0
    # The result CSVs go to the private Hub repo too, so they can be fetched when this session is gone.
    _results = repo_dir / "results"
    for _path in (_results / "zero_shot" / f"{RUN}.csv", _results / "zero_shot" / "validation" / f"{RUN}.csv", _results / "zero_shot_summary.csv"):
        if _path.exists():
            api.upload_file(path_or_fileobj=str(_path), path_in_repo=f"results/{_path.relative_to(_results)}", repo_id=HUB)
            print("uploaded", _path.relative_to(_results), "to", HUB)
    results_uploaded = True
    return (results_uploaded,)


@app.cell
def _(HUB, RUN, csv, mo, repo_dir, results_uploaded, run_dir, score_seconds, train_seconds):
    assert results_uploaded
    _rows = [r for r in csv.DictReader(open(repo_dir / "results" / "zero_shot_summary.csv")) if r["model"] == RUN]
    _keys = ["split", "clips", "WER_cdli", "CER_cdli", "utt_WER_cdli", "loops", "median_s_per_clip"]
    _table = "| " + " | ".join(_keys) + " |\n|" + "---|" * len(_keys) + "\n" + "\n".join("| " + " | ".join(r[k] for k in _keys) + " |" for r in _rows)
    _summary = (run_dir / "summary.json").read_text() if (run_dir / "summary.json").exists() else "no summary.json"
    mo.md(f"### Run `{RUN}` finished\nTraining {train_seconds / 60:.0f} min, scoring {score_seconds / 60:.0f} min. "
          f"`best.nemo`, `summary.json` and the result CSVs are in the private repo `{HUB}`.\n\n{_table}\n\n"
          f"```json\n{_summary[:1500]}\n```")
    return


if __name__ == "__main__":
    app.run()
