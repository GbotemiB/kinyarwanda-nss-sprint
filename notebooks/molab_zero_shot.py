# Zero-shot scoring of registry models on molab (marimo cloud notebook, Blackwell GPU), Kinyarwanda or Rwandan English (LANGUAGE).
# One button: clone the repo, install (torch held fixed), run src/zero_shot.py on the test split for each model, upload the per-clip CSVs and the
# summary to a PRIVATE Hugging Face repo (the per-clip file holds the test transcripts, so it must never go to a public repo).
# Run with SMOKE = True first (20 clips), then SMOKE = False (the whole test split). A rerun skips the clips already done.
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
    LANGUAGE = "en"                        # "ky" (Kinyarwanda) or "en" (Rwandan English)
    # names in src/models.py MODELS, scored one after the other. The English small-model sweep (zero-shot, about 6.3 GB of
    # transformers weights plus about 4 GB of NeMo weights, downloaded by molab, not by your own connection):
    MODELS = ["whisper-tiny-en", "whisper-base-en", "whisper-small-en", "whisper-tiny.en", "whisper-base.en", "whisper-small.en",
              "distil-small.en", "moonshine-tiny", "moonshine-base", "wav2vec2-base-960h",
              "whisper-tiny-cdli-ke-en", "whisper-small-cdli-ke-en", "whisper-small-cdli-ug-en",
              "fastconformer-ctc-en", "parakeet-ctc-0.6b", "parakeet-tdt-0.6b-v2"]
    NEMO_MODELS = {"fastconformer-ctc-en", "parakeet-ctc-0.6b", "parakeet-tdt-0.6b-v2"}  # these need nemo_toolkit (installed only if listed)
    SMOKE = True                           # True: 20 test clips. False: the whole test split (Kinyarwanda 1,169, English 1,115 clips)
    HUB = "oluwagbotty/zero-shot-results"  # PRIVATE repo for the per-clip CSVs (they hold the test transcripts)
    N_FLAGS = ["--n", "20"] if SMOKE else ["--all"]
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return BRANCH, HUB, LANGUAGE, MODELS, NEMO_MODELS, N_FLAGS, REPO, SMOKE, WORK


@app.cell
def _(os, subprocess, time):
    def sh(cmd, cwd=None):
        """Run a command, print its output as it arrives (tokens are hidden) and fail loudly. Returns the seconds it took."""
        secrets = [os.environ[k] for k in ("HF_TOKEN", "GITHUB_TOKEN") if k in os.environ and os.environ[k]]
        start = time.time()
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            if "seem to have been set" in line:  # transformers prints this once per Whisper clip; it is harmless
                continue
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
    go = mo.ui.run_button(label="Run the zero-shot scoring")
    return gh_token, go, hf_token


@app.cell
def _(HUB, LANGUAGE, MODELS, SMOKE, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md(f"## Zero-shot scoring on molab\nLanguage **{LANGUAGE}**, models **{', '.join(MODELS)}**, {'SMOKE: 20 test clips' if SMOKE else 'FULL: the whole test split'}. "
              f"Results go to the private repo `{HUB}`.\n\nType both tokens, then press the button once. Progress prints in the console panel."),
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
def _(MODELS, NEMO_MODELS, WORK, metadata, repo_dir, sh, sys):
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
    if NEMO_MODELS & set(MODELS):  # same install as scripts/molab/setup_env.py; numba-cuda[cu13] for the transducer (TDT) model
        sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
        sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "numba-cuda[cu13]"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "transformers>=4.45", "datasets>=3.0", "accelerate",
        "huggingface_hub", "jiwer", "pandas", "soundfile", "python-dotenv", "pyarrow"])
    sh([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'no GPU'; print('gpu', torch.cuda.get_device_name(0))"])
    return (constraints,)


@app.cell
def _(LANGUAGE, MODELS, N_FLAGS, constraints, repo_dir, sh, sys):
    assert constraints.exists()
    # The same scoring as every other model (greedy, 444 new tokens, loop check). The first run of each model downloads it (6.2 GB for
    # Whisper large) and the test audio. A rerun skips the clips already done.
    # A model that fails (for example a download or install problem) is reported and skipped, so one failure does not stop the sweep.
    score_seconds, failed = 0.0, []
    for _model in MODELS:
        try:
            score_seconds += sh([sys.executable, "src/zero_shot.py", _model, "--language", LANGUAGE, *N_FLAGS, "--device", "cuda"], cwd=str(repo_dir))
        except RuntimeError as _e:
            failed.append(_model)
            print(f"FAILED {_model}: {_e}")
    print("failed models:", failed or "none")
    return failed, score_seconds


@app.cell
def _(HUB, LANGUAGE, MODELS, failed, mo, os, repo_dir, score_seconds):
    import pandas as pd
    from huggingface_hub import HfApi

    import zero_shot

    # Upload to the PRIVATE repo. Stop if the repo exists and is public: the per-clip files hold the test transcripts.
    _api = HfApi(token=os.environ["HF_TOKEN"])
    _api.create_repo(HUB, private=True, exist_ok=True)
    assert _api.model_info(HUB).private, f"{HUB} is public: nothing was uploaded. Use a private repo."
    _results = repo_dir / "results"
    _out_dir, _summary = zero_shot.output_paths(LANGUAGE)
    _out_dir, _summary = _results / _out_dir.name, _results / _summary.name
    for _f in [*(_out_dir / f"{_m}.csv" for _m in MODELS if (_out_dir / f"{_m}.csv").exists()), _summary]:
        _api.upload_file(path_or_fileobj=str(_f), path_in_repo=f"results/{_f.relative_to(_results)}", repo_id=HUB)
        print("uploaded", _f.relative_to(_results), "to", HUB)
    # English: CDLI scores with the plain normaliser (WER, raw_WER, raw_utt_WER). Kinyarwanda: the CDLI-style columns.
    _keys = (["model", "clips", "raw_WER", "raw_utt_WER", "WER", "utt_WER", "CER", "utt_CER", "loops", "median_s_per_clip", "peak_memory_gb"] if LANGUAGE == "en"
             else ["model", "clips", "raw_WER_cdli", "raw_utt_WER_cdli", "WER_cdli", "utt_WER_cdli", "CER_cdli", "utt_CER_cdli", "loops", "median_s_per_clip",
                   "peak_memory_gb"])
    _table = pd.read_csv(_summary)
    _table = _table[_table["model"].isin(MODELS)][_keys]
    mo.md(f"### Done in {score_seconds / 60:.0f} min\n```\n{_table.to_string(index=False)}\n```\n\nFailed: {', '.join(failed) or 'none'}. "
          f"The per-clip CSVs are in the private repo `{HUB}`.")
    return


if __name__ == "__main__":
    app.run()
