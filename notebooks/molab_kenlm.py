# KenLM on molab (marimo cloud notebook): build the KenLM programs from source, make the text corpora, build word n-gram language models,
# and compare them by perplexity on the cleaned dev transcripts. No GPU is used. It decodes nothing yet: the decoding test comes next.
# One button runs everything. Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
# Text: the public Common Voice Kinyarwanda sentences, and the train transcripts of the CDLI dataset (never dev, test or extra).
# The language models contain n-grams of the train transcripts, which are CDLI data. They go to a PRIVATE Hub repo. Keep it private.
# The build needs a C++ compiler, cmake and Boost. They come from conda-forge through pixi, so no root access is needed.
import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    return Path, mo, os, subprocess, sys, time


@app.cell
def _(Path, os):
    # SETTINGS
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    KENLM_COMMIT = "4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"   # a fixed commit of github.com/kpu/kenlm (30 March 2025), not the moving master
    HUB = "oluwagbotty/kinyarwanda-ngram-lms"                    # private Hugging Face repo for the best language model
    TRAIN_WEIGHT = 20                                            # the train transcripts are repeated this many times in the mixed corpus
    ORDERS = ["3", "4", "5"]
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path("/tmp")) / "work"
    return BRANCH, HUB, KENLM_COMMIT, ORDERS, REPO, TRAIN_WEIGHT, WORK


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
    hf_token = mo.ui.text(kind="password", label="Hugging Face token (read the CDLI dataset, write to your own repo)", full_width=True)
    gh_token = mo.ui.text(kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="Build KenLM and the language models")
    return gh_token, go, hf_token


@app.cell
def _(HUB, ORDERS, TRAIN_WEIGHT, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md("## KenLM on molab\n"
              f"Builds KenLM from source, then language models of order {', '.join(ORDERS)} on two corpora: Common Voice only, and Common Voice plus the "
              f"train transcripts (repeated {TRAIN_WEIGHT} times). Compares them by perplexity on the dev transcripts. About 30 to 40 minutes, "
              f"most of it the toolchain install and the build. The best model goes to the private repo `{HUB}`.\n\n"
              "Type both tokens, then press the button once. Progress prints in the console panel (edit mode)."),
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
def _(repo_dir, sh, sys):
    assert repo_dir.exists()
    # Python packages for the corpus script (it reads the dataset metadata and writes the text files). It imports train_data for the text
    # cleaning, and that imports make_sample, which needs soundfile, and torch (preinstalled on molab). The check names a missing module at once.
    sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pandas", "numpy", "soundfile", "python-dotenv"])
    sh([sys.executable, "-c", "import torch, soundfile, numpy, pandas, dotenv, huggingface_hub; print('imports ok, torch', torch.__version__)"])
    packages_ready = True
    return (packages_ready,)


@app.cell
def _(KENLM_COMMIT, WORK, packages_ready, sh):
    assert packages_ready
    # Toolchain from conda-forge with pixi (cmake, make, a C++ compiler, Boost, compression libraries), then KenLM from a fixed commit.
    # The build takes a few minutes. The programs need the Boost shared libraries at run time, so their folder is kept (LIB_DIR).
    _script = f"""
set -e
cd {WORK}
if [ ! -x kenlm_bin/lmplz ]; then
  export PATH="$HOME/.pixi/bin:$PATH"
  command -v pixi >/dev/null || (curl -fsSL https://pixi.sh/install.sh | bash)
  export PATH="$HOME/.pixi/bin:$PATH"
  mkdir -p kenlm_env
  cd kenlm_env
  [ -f pixi.toml ] || pixi init . -c conda-forge
  pixi add cmake make cxx-compiler libboost-devel zlib bzip2 xz eigen
  cd ..
  curl -fsSL https://github.com/kpu/kenlm/archive/{KENLM_COMMIT}.tar.gz -o kenlm.tar.gz
  tar xzf kenlm.tar.gz
  cd kenlm_env
  pixi run bash -c "cd ../kenlm-{KENLM_COMMIT} && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && make -j8 lmplz build_binary query"
  cd ..
  mkdir -p kenlm_bin
  cp kenlm-{KENLM_COMMIT}/build/bin/lmplz kenlm-{KENLM_COMMIT}/build/bin/build_binary kenlm-{KENLM_COMMIT}/build/bin/query kenlm_bin/
fi
ls -la kenlm_bin
"""
    sh(["bash", "-c", _script])
    KENLM_BIN = WORK / "kenlm_bin"
    LIB_DIR = WORK / "kenlm_env" / ".pixi" / "envs" / "default" / "lib"
    return KENLM_BIN, LIB_DIR


@app.cell
def _(KENLM_BIN, LIB_DIR, sh):
    # The programs must start: print the usage line of each one (with the Boost libraries on the library path).
    for _tool in ("lmplz", "build_binary", "query"):
        sh(["bash", "-c", f"LD_LIBRARY_PATH={LIB_DIR} {KENLM_BIN}/{_tool} 2>&1 | head -3 || true"])
    tools_ready = True
    return (tools_ready,)


@app.cell
def _(TRAIN_WEIGHT, repo_dir, sh, sys, tools_ready):
    assert tools_ready
    # Corpora: Common Voice sentences (downloaded from the public repository) and the train transcripts, cleaned like training targets.
    # It prints how many identical sentences and how many out-of-vocabulary words the dev and test references have against each corpus.
    sh([sys.executable, "src/lm_corpus.py", "--fetch", "--train_weight", str(TRAIN_WEIGHT)], cwd=str(repo_dir))
    lm_text = repo_dir / "data" / "lm_text"
    return (lm_text,)


@app.cell
def _(KENLM_BIN, LIB_DIR, ORDERS, TRAIN_WEIGHT, WORK, lm_text, repo_dir, sh, sys):
    # Build the language models and compare them on the dev transcripts. Lower perplexity is better. The ARPA text files are removed, the
    # binaries are kept. Two corpora: Common Voice alone (open text, no train transcripts), and the mix.
    lm_dir = WORK / "lms"
    for _name, _corpus in (("cv", lm_text / "corpus_cv.txt"), ("mix", lm_text / f"corpus_mix_w{TRAIN_WEIGHT}.txt")):
        sh([sys.executable, "src/build_lm.py", "--kenlm_bin", str(KENLM_BIN), "--lib_dir", str(LIB_DIR), "--corpus", str(_corpus),
            "--dev", str(lm_text / "dev_refs.txt"), "--out_dir", str(lm_dir), "--name", _name, "--orders", *ORDERS], cwd=str(repo_dir))
    return (lm_dir,)


@app.cell
def _(HUB, lm_dir, mo, os):
    from huggingface_hub import HfApi

    # Upload the two 5-gram models (Common Voice only, and the mix), so the decoding test can compare them. The perplexities are in the log above.
    # The repo must stay private: the mix model holds n-grams of the CDLI train transcripts. A 5-gram binary can be several hundred MB.
    _api = HfApi()
    _api.create_repo(HUB, private=True, exist_ok=True)
    _uploaded = []
    for _file in sorted(lm_dir.glob("*_5gram.bin")):
        _api.upload_file(path_or_fileobj=str(_file), path_in_repo=_file.name, repo_id=HUB)
        _uploaded.append(f"{_file.name} ({_file.stat().st_size / 1e6:.0f} MB)")
    mo.md("### Done\nUploaded to the private repo `" + HUB + "`: " + ", ".join(_uploaded) + ".\n\nSend the console log with the perplexity rows "
          "(`ppl_with_oov`, `ppl_without_oov`) to compare the models.")
    return


if __name__ == "__main__":
    app.run()
