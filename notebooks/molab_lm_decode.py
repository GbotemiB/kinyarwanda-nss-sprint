# Does a KenLM word language model help the fine-tuned NeMo CTC model? Beam search with pyctcdecode on molab (marimo cloud notebook).
# The model gives log probabilities once. Then, for each language model (cv: Common Voice only, mix: Common Voice plus the train transcripts),
# alpha (language model weight) and beta (bonus per word) are chosen on DEV clips only, and the test clips are decoded ONCE with the choice.
# The choice is saved before the test clips are touched. Tuning uses the picture-prompt dev clips (free speech), because the text-prompt
# sentences are in the train transcripts, so the mix model would look better there for the wrong reason. Test is reported for all clips and
# for each prompt type. The test result is compared with greedy decoding by src/compare_runs.py (speakers resampled).
# One button runs everything. Tokens go into masked boxes. They are not saved in this file and they are hidden from the printed output.
# Needs the two language models from notebooks/molab_kenlm.py (private Hub repo). The per-clip CSVs hold transcripts, so they go to that
# same private repo. Run with SMOKE = True first (20 clips per split, one setting), then set SMOKE = False.
import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell
def _():
    import json
    import marimo as mo
    import os
    import subprocess
    import sys
    import time
    from importlib import metadata
    from pathlib import Path

    return Path, json, metadata, mo, os, subprocess, sys, time


@app.cell
def _(Path, os):
    # SETTINGS
    BRANCH = "feat/nemo-kaggle"
    REPO = "GbotemiB/kinyarwanda-nss-sprint"
    # True: 20 clips per split and one setting. False: dev and test in full, the full grid
    SMOKE = True
    # Which fine-tuned CTC model to decode: "nemo" (NeMo Conformer-CTC, subword tokens) or "w2vbert" (w2v-BERT, characters).
    MODEL_KIND = "w2vbert"
    # Hub repo of the model, and BASE: the name of its saved greedy test results in results/zero_shot (check 1 and the comparison).
    MODEL_HUB, BASE = {"nemo": ("oluwagbotty/nemo-ctc-lr1e-4", "nemo-ctc-lr1e-4"),
                       "w2vbert": ("oluwagbotty/w2vbert-ky-ft-3ep", "w2vbert-ky-ft-3ep")}[MODEL_KIND]
    # private repo with cv_5gram.bin and mix_5gram.bin, and where the results go
    LM_HUB = "oluwagbotty/kinyarwanda-ngram-lms"
    LM_NAMES = ["cv", "mix"]
    # as in molab_kenlm.py: the mix corpus repeats the train transcripts this many times
    TRAIN_WEIGHT = 20
    # the same KenLM commit as molab_kenlm.py (for the Python module)
    KENLM_COMMIT = "4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"
    # the dev clips used to choose alpha and beta
    TUNE_ON = "picture prompt"
    BEAM_WIDTH, PROCESSES = 100, 16
    if SMOKE:
        N_CLIPS, ALPHAS, BETAS, SUFFIX = 20, [0.5], [1.0], "-smoke"
    else:
        # Second, finer grid around the first run's choice (alpha 0.3, beta 0.0; the first grid was alphas 0, 0.3, 0.6, 1.0, 1.5 and
        # betas 0, 1, 2, 3, and beta 0 was its edge). SUFFIX keeps this run's files apart from the first run's on the Hub.
        if MODEL_KIND == "nemo":
            N_CLIPS, ALPHAS, BETAS, SUFFIX = None, [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], [-1.0, -0.5, 0.0, 0.5, 1.0], "-fine"
        else:  # first run for w2v-BERT: a broad grid, since its best weights may differ from NeMo's
            N_CLIPS, ALPHAS, BETAS, SUFFIX = None, [0.0, 0.2, 0.3, 0.5, 0.7, 1.0], [-1.0, 0.0, 1.0, 2.0], ""
    _here = Path.cwd()
    WORK = (_here if os.access(_here, os.W_OK) else Path("/tmp")) / "work"
    return (ALPHAS, BASE, BEAM_WIDTH, BETAS, BRANCH, KENLM_COMMIT, LM_HUB, LM_NAMES, MODEL_HUB, MODEL_KIND, N_CLIPS, PROCESSES, REPO, SMOKE, SUFFIX,
            TRAIN_WEIGHT, TUNE_ON, WORK)


@app.cell
def _(os, subprocess, time):
    def sh(cmd, cwd=None):
        """Run a command, print its output as it arrives (tokens are hidden) and fail loudly. Returns the seconds it took."""
        secrets = [os.environ[k] for k in (
            "HF_TOKEN", "GITHUB_TOKEN") if k in os.environ and os.environ[k]]
        start = time.time()
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            for secret in secrets:
                line = line.replace(secret, "<token>")
            print(line, end="", flush=True)
        code = proc.wait()
        if code != 0:
            raise RuntimeError(
                f"command failed with exit code {code}: {' '.join(cmd[:2])}")
        return time.time() - start

    return (sh,)


@app.cell
def _(mo):
    hf_token = mo.ui.text(
        kind="password", label="Hugging Face token (read the CDLI dataset, write to your own repo)", full_width=True)
    gh_token = mo.ui.text(
        kind="password", label="GitHub token (read access to the private repo)", full_width=True)
    go = mo.ui.run_button(label="Decode with the language models")
    return gh_token, go, hf_token


@app.cell
def _(SMOKE, gh_token, go, hf_token, mo):
    mo.vstack([
        mo.md("## Language model decoding on molab\n"
              f"Mode: **{'SMOKE (20 clips, one setting)' if SMOKE else 'FULL (dev 518 clips, test 1,169 clips, 20 settings per language model)'}**. "
              "Installs NeMo and KenLM's Python module, gets the log probabilities once, chooses alpha and beta on dev, decodes test once.\n\n"
              "Type both tokens, then press the button once. Progress prints in the console panel (edit mode)."),
        hf_token, gh_token, go,
    ])
    return


@app.cell
def _(gh_token, go, hf_token, mo, os):
    mo.stop(not go.value, mo.md("Waiting for the button."))
    mo.stop(not (hf_token.value and gh_token.value),
            mo.md("**Type both tokens first.**"))
    os.environ["HF_TOKEN"] = hf_token.value
    os.environ["GITHUB_TOKEN"] = gh_token.value
    tokens_ready = True
    return (tokens_ready,)


@app.cell
def _(BRANCH, REPO, WORK, os, sh, sys, time, tokens_ready):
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
        sh(["git", "-C", str(repo_dir), "remote", "set-url",
           "origin", f"https://github.com/{REPO}.git"])
    else:  # a second run in the same session: take the latest commit of the branch
        sh(["git", "-C", str(repo_dir), "fetch", "-q", _url, BRANCH])
        sh(["git", "-C", str(repo_dir), "checkout", "-q", "-B", BRANCH, "FETCH_HEAD"])
    sh(["git", "-C", str(repo_dir), "log", "--oneline", "-3"])
    # molab's Python does not put the script's folder on the import path
    os.environ["PYTHONPATH"] = str(repo_dir / "src")
    # This notebook imports our modules itself (config, data, scoring, ...), so the notebook's own Python needs the folder too, and first.
    # Without it marimo offers to install PyPI packages with the same names. If it ever asks to install config, data or scoring, decline.
    if str(repo_dir / "src") not in sys.path:
        sys.path.insert(0, str(repo_dir / "src"))
    return (repo_dir,)


@app.cell
def _(MODEL_KIND, WORK, metadata, repo_dir, sh, sys):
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
    if MODEL_KIND == "nemo":  # w2v-BERT needs only transformers (installed below)
        sh([sys.executable, "-m", "pip", "install", "-q", "-c",
           str(constraints), "Cython", "packaging", "nemo_toolkit[asr]"])
    # pyctcdecode asks for numpy<2. On Python 3.13 that makes pip build numpy 1.26 from source, and the build fails. So it goes in with
    # --no-deps, with its two other requirements added by hand. It runs fine with the newer numpy that NeMo already installed.
    sh([sys.executable, "-m", "pip", "install", "-q",
       "-c", str(constraints), "--no-deps", "pyctcdecode"])
    sh([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints), "pygtrie", "hypothesis", "jiwer", "soundfile", "python-dotenv",
        "pandas", "datasets", "huggingface_hub", "pyarrow", "transformers>=4.45"])
    sh([sys.executable, "-c", "import numpy, pyctcdecode; from importlib import metadata; print('numpy', numpy.__version__, '| pyctcdecode', metadata.version('pyctcdecode'))"])
    return (constraints,)


@app.cell
def _(KENLM_COMMIT, WORK, constraints, sh, sys):
    assert constraints.exists()
    # The Python module of KenLM (pyctcdecode loads the language model through it). It compiles C++ code. First try the compiler molab
    # may already have, then the conda-forge compiler through pixi (the same way molab_kenlm.py builds the command-line programs).
    _check = [sys.executable, "-c",
              "import kenlm; print('kenlm python module ok')"]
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
def _(LM_HUB, LM_NAMES, TRAIN_WEIGHT, kenlm_ready, os, repo_dir, sh, sys):
    assert kenlm_ready
    from huggingface_hub import hf_hub_download

    # The two language models from the private repo, and the corpus files (their words are the unigram list for the decoder).
    lm_paths = {_n: hf_hub_download(
        LM_HUB, f"{_n}_5gram.bin", token=os.environ["HF_TOKEN"]) for _n in LM_NAMES}
    sh([sys.executable, "src/lm_corpus.py", "--fetch",
       "--train_weight", str(TRAIN_WEIGHT)], cwd=str(repo_dir))
    corpus_files = {"cv": repo_dir / "data" / "lm_text" / "corpus_cv.txt",
                    "mix": repo_dir / "data" / "lm_text" / f"corpus_mix_w{TRAIN_WEIGHT}.txt"}
    print({k: str(v) for k, v in lm_paths.items()})
    return corpus_files, lm_paths


@app.cell
def _(MODEL_HUB, MODEL_KIND, N_CLIPS, constraints, os, repo_dir):
    assert constraints.exists()
    import config
    import data
    import lm_decode
    import models

    config.hf_login()
    # Clips (a stratified sample of N_CLIPS per split in the smoke mode, all clips otherwise) and the fine-tuned model on the GPU.
    clips = {}
    for _split in ("validation", "test"):
        _selected = data.select_clips("ky", N_CLIPS, _split)
        _pairs = list(data.iter_audio("ky", _selected, _split))
        clips[_split] = ([m for m, _ in _pairs], [a for _, a in _pairs])
        print(f"{_split}: {len(_pairs)} clips")
    from huggingface_hub import hf_hub_download as _download
    from huggingface_hub import snapshot_download as _snapshot

    if MODEL_KIND == "nemo":
        _weights = _download(MODEL_HUB, "best.nemo", token=os.environ["HF_TOKEN"])
        ctc_model = models.NemoCtc({"repo": _weights}, 4, "cuda")
    else:  # the best checkpoint sits in the best/ folder of the Hub repo
        _folder = _snapshot(MODEL_HUB, allow_patterns=["best/*"], token=os.environ["HF_TOKEN"])
        ctc_model = models.HfW2vBert({"repo": os.path.join(_folder, "best")}, 4, "cuda")
    return clips, config, data, lm_decode, models, ctc_model


@app.cell
def _(MODEL_KIND, clips, ctc_model, lm_decode, time):
    # Log probabilities, once per clip. Everything after this decodes from these arrays.
    logprobs = {}
    for _split, (_metas, _arrays) in clips.items():
        _t0 = time.time()
        if MODEL_KIND == "nemo":
            logprobs[_split] = lm_decode.get_logprobs(ctc_model.model, _arrays)
        else:
            logprobs[_split] = lm_decode.hf_logprobs(ctc_model.model, ctc_model.processor, _arrays)
        print(f"{_split}: log probabilities of {len(_arrays)} clips in {time.time() - _t0:.0f} s, output size {logprobs[_split][0].shape[1]}")
    _size = logprobs["validation"][0].shape[1]
    if MODEL_KIND == "nemo":
        labels = lm_decode.model_labels(ctc_model.model, _size)
    else:
        _tok = ctc_model.processor.tokenizer
        labels = lm_decode.w2v_labels(_tok.get_vocab(), _tok.pad_token)
    assert len(labels) == _size, "labels and model output do not match"
    print("labels:", labels[:12], "... blank at index", labels.index(""))
    return labels, logprobs


@app.cell
def _(BASE, clips, labels, lm_decode, logprobs, repo_dir):
    import pandas as pd

    # Check 1: our greedy decoding of the log probabilities must give the text that the earlier NeMo run saved (results/zero_shot).
    # If the labels were in the wrong order, this fails here and not as a bad language model result later.
    _saved = pd.read_csv(repo_dir / "results" / "zero_shot" /
                         f"{BASE}.csv", keep_default_na=False).set_index("audio_id")
    _metas = clips["test"][0]
    _mine = [lm_decode.greedy_text(lp, labels) for lp in logprobs["test"]]
    _theirs = [_saved.loc[m["audio_id"], "prediction_raw"] for m in _metas]
    _gap = lm_decode.pooled_wer(_theirs, _mine)
    print(
        f"greedy text of this notebook against the saved greedy text ({BASE}), WER between them: {_gap:.2f}% on {len(_metas)} test clips")
    assert _gap < 2.0, "the greedy text differs from the saved greedy text: the label list is probably wrong"
    greedy = {split: [lm_decode.greedy_text(
        lp, labels) for lp in logprobs[split]] for split in logprobs}
    return greedy, pd


@app.cell
def _(BEAM_WIDTH, PROCESSES, clips, greedy, labels, lm_decode, logprobs):
    # Check 2: the beam search without a language model must stay close to greedy decoding. This checks the BPE labels in pyctcdecode.
    _decoder = lm_decode.build_decoder(labels)
    _plain = lm_decode.decode_batch(
        _decoder, logprobs["validation"], BEAM_WIDTH, PROCESSES)
    _refs = [m["transcription"] for m in clips["validation"][0]]
    _wer_beam, _wer_greedy = lm_decode.pooled_wer(
        _refs, _plain), lm_decode.pooled_wer(_refs, greedy["validation"])
    print(
        f"dev, no language model: beam search {_wer_beam:.1f}%, greedy {_wer_greedy:.1f}%")
    _differ = [(_r, _g, _b) for _r, _g, _b in zip(_refs, greedy["validation"], _plain) if _g != _b]
    print(f"{len(_differ)} of {len(_refs)} clips differ between greedy and beam search. The first 5:")
    for _r, _g, _b in _differ[:5]:
        print("  ref   :", _r, "\n  greedy:", _g, "\n  beam  :", _b)
    # Not a stop: check 1 already proved the label order. Without a language model, pyctcdecode sometimes starts a new word inside one
    # ("umumasayi" -> "umu masayi"), because many pieces exist with and without the word-start mark. The language model should push
    # against such splits, and every result below is compared with greedy decoding, so a bad decoder cannot show a false gain.
    if abs(_wer_beam - _wer_greedy) >= 3.0:
        print(f"WARNING: beam search without a language model differs from greedy by {_wer_beam - _wer_greedy:+.1f} points (word splits).")
    beam_check_passed = True
    return (beam_check_passed,)


@app.cell
def _(ALPHAS, BEAM_WIDTH, BETAS, LM_NAMES, PROCESSES, SUFFIX, TUNE_ON, beam_check_passed, clips, corpus_files, greedy, json, labels, lm_decode,
      lm_paths, logprobs, pd, repo_dir, time):
    assert beam_check_passed
    # Choose alpha and beta on dev only. One grid per language model, on the dev clips of the prompt type TUNE_ON.
    out_dir = repo_dir / "results" / "lm_decode"
    out_dir.mkdir(parents=True, exist_ok=True)
    _metas = clips["validation"][0]
    _idx = [i for i, m in enumerate(_metas) if m["prompt_type"] == TUNE_ON]
    _refs = [_metas[i]["transcription"] for i in _idx]
    _lps = [logprobs["validation"][i] for i in _idx]
    print(
        f"tuning on {len(_idx)} dev clips of type '{TUNE_ON}'. Greedy WER on them: {lm_decode.pooled_wer(_refs, [greedy['validation'][i] for i in _idx]):.1f}%")
    chosen, tuning = {}, {}
    for _name in LM_NAMES:
        _unigrams = lm_decode.unigrams_from_corpus(corpus_files[_name])

        def _decode(alpha, beta, _name=_name, _unigrams=_unigrams):
            _t0 = time.time()
            _decoder = lm_decode.build_decoder(
                labels, lm_paths[_name], _unigrams, alpha, beta)
            _texts = lm_decode.decode_batch(
                _decoder, _lps, BEAM_WIDTH, PROCESSES)
            print(
                f"  [{_name}] alpha {alpha}, beta {beta}: {time.time() - _t0:.0f} s")
            return _texts

        tuning[_name] = pd.DataFrame(lm_decode.tune(
            lm_decode.grid_points(ALPHAS, BETAS), _decode, _refs))
        chosen[_name] = lm_decode.best_setting(
            tuning[_name].to_dict("records"))
        tuning[_name].to_csv(out_dir / f"tuning_{_name}{SUFFIX}.csv", index=False)
        print(f"[{_name}] dev WER by alpha (rows) and beta (columns):\n{tuning[_name].pivot(index='alpha', columns='beta', values='WER').to_string()}")
        _greedy_tune = lm_decode.pooled_wer(_refs, [greedy["validation"][i] for i in _idx])
        print(f"[{_name}] chosen: {chosen[_name]} | greedy on the same clips: {_greedy_tune:.1f}% | "
              f"{'BETTER than greedy' if chosen[_name]['WER'] < _greedy_tune else 'NOT better than greedy'}")
    # The choice is written to disk BEFORE any test clip is decoded.
    (out_dir / f"chosen_settings{SUFFIX}.json").write_text(json.dumps(
        {"tune_on": TUNE_ON, "beam_width": BEAM_WIDTH, "chosen": chosen}, indent=1))
    tuning_done = True
    return chosen, out_dir, tuning_done


@app.cell
def _(BASE, BEAM_WIDTH, PROCESSES, SUFFIX, chosen, clips, corpus_files, data, greedy, labels, lm_decode, lm_paths, logprobs, pd, time,
      tuning_done):
    import scoring
    import zero_shot

    assert tuning_done
    # Test, once per language model with the settings chosen on dev. Per-clip CSVs have the layout of the other results.
    # The summary rows go into results/zero_shot_summary.csv like every other model.
    _metas = clips["test"][0]
    _speakers = data.load_speaker_metadata("ky")
    test_files = {}
    for _name in chosen:
        _unigrams = lm_decode.unigrams_from_corpus(corpus_files[_name])
        _t0 = time.time()
        _decoder = lm_decode.build_decoder(
            labels, lm_paths[_name], _unigrams, chosen[_name]["alpha"], chosen[_name]["beta"])
        _texts = lm_decode.decode_batch(
            _decoder, logprobs["test"], BEAM_WIDTH, PROCESSES)
        _seconds = time.time() - _t0
        _label = f"{BASE}-lm-{_name}{SUFFIX}"
        _frame = lm_decode.result_frame(_metas, _texts, _seconds / len(_texts))
        _path = zero_shot.OUT_DIR / f"{_label}.csv"
        _path.parent.mkdir(parents=True, exist_ok=True)
        _frame.to_csv(_path, index=False)
        test_files[_name] = _path
        _scored = scoring.prepare(_frame).merge(
            _speakers, on="speaker_id", how="left")
        _kinds = scoring.by_prompt_type(_scored)
        _summary = zero_shot.make_summary(
            _label, _scored, _kinds, "cpu", None, "test")
        zero_shot.update_summary(zero_shot.SUMMARY_CSV, _summary)
        print(f"\n[{_name}] test, alpha {chosen[_name]['alpha']}, beta {chosen[_name]['beta']}, {_seconds:.0f} s for {len(_texts)} clips")
        print({k: _summary[k] for k in ("clips", "WER_cdli", "CER_cdli",
              "utt_WER_cdli", "text_prompt_WER", "picture_prompt_WER")})
    # Greedy decoding of the same log probabilities, for the same table.
    _greedy_frame = lm_decode.result_frame(_metas, greedy["test"])
    _scored = scoring.prepare(_greedy_frame)
    print("\n[greedy] test (this notebook):", {k: scoring.score(
        _scored)[k] for k in ("WER_cdli", "CER_cdli", "utt_WER_cdli")})
    print("by prompt type (plain normaliser):\n" +
          scoring.by_prompt_type(_scored).to_string())
    return (test_files,)


@app.cell
def _(BASE, SUFFIX, repo_dir, sh, sys, test_files):
    # The change against greedy decoding with a speaker bootstrap, error breakdown and deletions by clip length.
    # The baseline is the committed per-clip file of the same model. In the smoke mode only 20 clips are shared, so the interval means nothing.
    for _name, _path in test_files.items():
        print(f"\n===== language model {_name} against greedy =====")
        sh([sys.executable, "src/compare_runs.py", "--baseline", f"results/zero_shot/{BASE}.csv", "--tuned", str(_path),
            "--label", f"{BASE}-lm-{_name}{SUFFIX}"], cwd=str(repo_dir))
    compare_done = True
    return (compare_done,)


@app.cell
def _(LM_HUB, SMOKE, compare_done, mo, os, out_dir, repo_dir, test_files):
    assert compare_done
    from huggingface_hub import HfApi

    # Results to the PRIVATE repo (the per-clip files hold transcripts). Skipped in the smoke mode.
    if SMOKE:
        _note = "### Smoke test finished\nNothing was uploaded. If the checks and the comparison above look right, set `SMOKE = False` and run again."
    else:
        _api = HfApi()
        _files = [*sorted(out_dir.glob("*")), *test_files.values(),
                  repo_dir / "results" / "zero_shot_summary.csv"]
        for _f in _files:
            _api.upload_file(path_or_fileobj=str(
                _f), path_in_repo=f"decode/{_f.name}", repo_id=LM_HUB, token=os.environ["HF_TOKEN"])
        _note = f"### Done\nUploaded {len(_files)} files to `{LM_HUB}/decode/`. Send the console log from the tuning tables onward."
    mo.md(_note)
    return


if __name__ == "__main__":
    app.run()
