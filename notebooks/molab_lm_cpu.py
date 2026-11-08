# CPU cost of the final system on molab (the Mac cannot install NeMo or KenLM's Python module): the fine-tuned NeMo CTC model plus the
# KenLM beam search, timed per clip on the CPU (no GPU is used), with 10 and 2 threads, on the same 10 sample clips as the Mac table.
# Also times NeMo greedy decoding on the same machine in the same session, so the language model's extra cost is a fair difference.
# One button: clone, install NeMo, pyctcdecode and KenLM's Python module, download the model and the language models, make the word
# lists, make the sample, benchmark. The rows (numbers only, no transcripts) go to the private language-model repo under cpu/.
# Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
# Caution: the molab CPU is a 20-core server CPU, faster than a budget laptop. Treat the 2-thread rows as a rough stand-in only.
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
    MODEL_HUB = "oluwagbotty/nemo-ctc-lr1e-4"        # the fine-tuned NeMo CTC model (best.nemo)
    LM_HUB = "oluwagbotty/kinyarwanda-ngram-lms"     # private: cv_5gram.bin, mix_5gram.bin; the benchmark rows go here under cpu/
    LM_NAMES = ["mix", "cv"]
    ALPHA, BETA = "0.3", "0.0"                       # chosen on dev by the first language model decoding run (src/lm_decode_run.py)
    TRAIN_WEIGHT = 20                                # as in molab_kenlm.py
    KENLM_COMMIT = "4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"
    THREADS, CLIPS = ["10", "2"], "10"               # the same as the Mac benchmark
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path(tempfile.gettempdir())) / "work"
    return ALPHA, BETA, BRANCH, CLIPS, KENLM_COMMIT, LM_HUB, LM_NAMES, MODEL_HUB, REPO, THREADS, TRAIN_WEIGHT, WORK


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
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read the CDLI dataset and the private language models)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="Run the CPU benchmark")
    return gh_token, go, hf_token


@app.cell
def _(gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md("## CPU cost of NeMo + KenLM on molab\nTimes the model and the beam search per clip on the CPU, with 10 and 2 threads, "
              "and NeMo greedy decoding on the same machine. About 20 to 30 minutes, most of it installs.\n\n"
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
    # Hold the installed torch builds fixed (a pip install that swaps torch could drop Blackwell support), then NeMo and the decoder.
    _pins = []
    for _name in ("torch", "torchaudio", "torchvision"):
        try:
            _pins.append(f"{_name}=={metadata.version(_name)}")
        except metadata.PackageNotFoundError:
            pass
    constraints = WORK / "constraints.txt"
    constraints.write_text("\n".join(_pins) + "\n")
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
    # pyctcdecode asks for numpy<2, which makes pip build numpy 1.26 from source on Python 3.13 (it fails). So --no-deps, plus its
    # two other requirements by hand. It runs fine with the newer numpy that NeMo installed.
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "--no-deps", "pyctcdecode"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "pygtrie", "hypothesis", "jiwer", "soundfile", "python-dotenv",
        "pandas", "datasets", "huggingface_hub", "pyarrow", "transformers>=4.45"])
    return (constraints,)


@app.cell
def _(KENLM_COMMIT, WORK, constraints, sh, sys):
    assert constraints.exists()
    # KenLM's Python module (pyctcdecode loads the language model through it), built as in scripts/molab/setup_env.py.
    _check = [sys.executable, "-c", "import kenlm; print('kenlm python module ok')"]
    try:
        sh(_check)
    except RuntimeError:
        _script = f"""
set -e
export PATH="$HOME/.pixi/bin:$PATH"
command -v pixi >/dev/null || (curl -fsSL https://pixi.sh/install.sh | bash)
export PATH="$HOME/.pixi/bin:$PATH"
mkdir -p {WORK}/kenlm_py_env && cd {WORK}/kenlm_py_env
[ -f pixi.toml ] || pixi init . -c conda-forge
pixi add cxx-compiler make cmake libboost-devel zlib bzip2 xz eigen
export CMAKE_POLICY_VERSION_MINIMUM=3.5
curl -fsSL https://github.com/kpu/kenlm/archive/{KENLM_COMMIT}.tar.gz -o kenlm.tar.gz
rm -rf kenlm_src && mkdir kenlm_src && tar xzf kenlm.tar.gz -C kenlm_src --strip-components=1
cd kenlm_src
# The KenLM source ships python/kenlm.cpp made by Cython 0.29, which does not compile for Python 3.13. Make it again from kenlm.pyx.
{sys.executable} -m pip install -q -c {constraints} "Cython>=3.1"
{sys.executable} -m cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp
pixi run --manifest-path ../pixi.toml {sys.executable} -m pip install -q -c {constraints} .
"""
        sh(["bash", "-c", _script])
        sh(_check)
    kenlm_ready = True
    return (kenlm_ready,)


@app.cell
def _(LM_HUB, LM_NAMES, MODEL_HUB, TRAIN_WEIGHT, WORK, kenlm_ready, os, repo_dir, sh, sys):
    assert kenlm_ready
    from huggingface_hub import hf_hub_download

    # The model, the language models, and their word lists (pyctcdecode needs the words next to the KenLM file). The word lists come
    # from the corpus files, made again here (the Common Voice download is about 200 MB).
    weights = hf_hub_download(MODEL_HUB, "best.nemo", token=os.environ["HF_TOKEN"])
    lm_paths = {_n: hf_hub_download(LM_HUB, f"{_n}_5gram.bin", token=os.environ["HF_TOKEN"]) for _n in LM_NAMES}
    sh([sys.executable, "src/lm_corpus.py", "--fetch", "--train_weight", str(TRAIN_WEIGHT)], cwd=str(repo_dir))
    _corpus = {"cv": repo_dir / "data" / "lm_text" / "corpus_cv.txt", "mix": repo_dir / "data" / "lm_text" / f"corpus_mix_w{TRAIN_WEIGHT}.txt"}
    unigram_files = {}
    for _n in LM_NAMES:
        unigram_files[_n] = WORK / f"unigrams_{_n}.txt"
        sh([sys.executable, "-c", f"import lm_decode; open({str(unigram_files[_n])!r}, 'w', encoding='utf-8').write("
            f"'\\n'.join(lm_decode.unigrams_from_corpus({str(_corpus[_n])!r})))"], cwd=str(repo_dir))
        print(_n, "word list:", sum(1 for _ in open(unigram_files[_n], encoding="utf-8")), "words")
    # The same 20-clip sample as on the Mac (5 test speakers, a fixed seed); the benchmark uses the first CLIPS of it.
    sh([sys.executable, "src/make_sample.py", "ky", "20", "4"], cwd=str(repo_dir))
    files_ready = True
    return files_ready, lm_paths, unigram_files, weights


@app.cell
def _(ALPHA, BETA, CLIPS, LM_NAMES, THREADS, files_ready, lm_paths, repo_dir, sh, sys, unigram_files, weights):
    assert files_ready
    # CUDA_VISIBLE_DEVICES is empty, so nothing can use the GPU. Greedy NeMo first (same machine, same session), then NeMo + each LM.
    _cpu_only = ["env", "CUDA_VISIBLE_DEVICES="]
    sh([*_cpu_only, sys.executable, "src/cpu_benchmark.py", "nemo-ctc-ft", "--weights", weights, "--label", "nemo-ctc-lr1e-4 (molab, same session)",
        "--threads", *THREADS, "--clips", CLIPS], cwd=str(repo_dir))
    for _n in LM_NAMES:
        sh([*_cpu_only, sys.executable, "src/lm_cpu_benchmark.py", "--weights", weights, "--lm", lm_paths[_n], "--unigrams", str(unigram_files[_n]),
            "--label", f"nemo-ctc-lr1e-4+lm-{_n}", "--alpha", ALPHA, "--beta", BETA, "--threads", *THREADS, "--clips", CLIPS],
           cwd=str(repo_dir))
    bench_done = True
    return (bench_done,)


@app.cell
def _(LM_HUB, bench_done, mo, os, repo_dir):
    import pandas as pd
    from huggingface_hub import HfApi

    assert bench_done
    # The rows of this session (numbers only) to the private language-model repo, and on screen.
    _all = pd.read_csv(repo_dir / "results" / "cpu_benchmark.csv")
    _rows = _all[_all["model"].str.startswith("nemo-ctc-lr1e-4")].tail(6)
    _out = repo_dir / "results" / "cpu_benchmark_lm.csv"
    _rows.to_csv(_out, index=False)
    _api = HfApi(token=os.environ["HF_TOKEN"])
    assert _api.model_info(LM_HUB).private, f"{LM_HUB} is not private: nothing was uploaded."
    _api.upload_file(path_or_fileobj=str(_out), path_in_repo="cpu/cpu_benchmark_lm.csv", repo_id=LM_HUB)
    mo.md("### Done\n```\n" + _rows.to_string(index=False) + f"\n```\n\nUploaded to `{LM_HUB}/cpu/cpu_benchmark_lm.csv`. Send this table back.")
    return


if __name__ == "__main__":
    app.run()
