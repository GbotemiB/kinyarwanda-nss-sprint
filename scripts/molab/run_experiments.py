# Run the fine-tuning experiments of experiments/finetune.yaml one after another (made for molab, works on any Linux GPU machine).
# For each experiment: skip it if its Hub repo already has experiment.json; otherwise a quick check (a few training steps), training
# (Whisper and w2v-BERT push checkpoints to the Hub and resume from them in a new session; NeMo restarts), dev and test scoring with
# src/zero_shot.py, optional KenLM decoding and ONNX export (CTC models), then uploads to PRIVATE Hub repos and experiment.json last.
# One failing experiment is reported and the next one starts. Tokens come from the environment (HF_TOKEN, WANDB_API_KEY) and are
# hidden in the printed output. Run from the repo root with PYTHONPATH=src.
# Usage: python scripts/molab/run_experiments.py --work /marimo/work --hub_user oluwagbotty [--only NAME ...] [--dry_run]
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # config, zero_shot, lm_corpus
KINDS = {"whisper", "nemo_ctc", "nemo_rnnt", "w2vbert"}
W2VBERT_BASE = "badrex/w2v-bert-2.0-kinyarwanda-asr"  # fixed in src/finetune_w2vbert.py (BASE_MODEL)
LM_REPOS = {"en": "english-ngram-lms", "ky": "kinyarwanda-ngram-lms"}  # private repos with cv_5gram.bin and mix_5gram.bin
TRAIN_WEIGHT = 20  # the mix corpus repeats the train transcripts this many times (as when the language models were built)
DONE_FILE = "experiment.json"
# Licence of each start model (from its Hugging Face card, checked 7 Nov 2026). A model fine-tuned from a start model with a known licence
# goes to a PUBLIC repo with a model card (the CDLI terms allow publishing trained models with the attribution below; the dataset and
# its transcripts are never uploaded). The CDLI Ugandan English Whisper small card states no licence; Emmanuel decided on 7 Nov 2026 to
# publish its fine-tunes anyway, as "other" with a note on the card that the licence is not confirmed (UNCONFIRMED_LICENCE). The Kenyan
# one is not listed, so its fine-tunes stay private. Per-clip results (they hold transcripts) and the mix language models always stay private.
BASE_LICENCES = {"openai/whisper-small": "apache-2.0", "nvidia/stt_en_fastconformer_ctc_large": "cc-by-4.0",
                 "nvidia/parakeet-ctc-0.6b": "cc-by-4.0", "nvidia/parakeet-tdt-0.6b-v2": "cc-by-4.0",
                 "nvidia/stt_rw_conformer_ctc_large": "cc-by-4.0", "badrex/w2v-bert-2.0-kinyarwanda-asr": "cc-by-4.0",
                 "cdli/whisper-small_finetuned_ugandan_english_nonstandard_speech_v1.0": "other"}
UNCONFIRMED_LICENCE = ("The start model's card states no licence, and CDLI has not confirmed one yet. This model inherits whatever terms "
                       "apply to the start model; check them with CDLI before reuse.")
ATTRIBUTION = ("Data sourced from the CDLI Non-Standard Speech Dataset, Centre for Digital Language Inclusion, UCL, 2025. "
               "This project was funded by UK International Development through the AT2030 Programme with support from Google.org.")
DATASETS = {"ky": "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0", "en": "cdli/rwandan_english_nonstandard_speech_v1.0"}


def load_experiments(path):
    """The experiments of the YAML file with the defaults filled in. Checks names, kinds and languages before anything runs."""
    cfg = yaml.safe_load(Path(path).read_text())
    defaults, out, seen = cfg["defaults"], [], set()
    for e in cfg["experiments"]:
        exp = {"seed": 42, "lm": False, "onnx": False, "noise_aug": False, "noise_eval": False, "train_fraction": 1.0, "args": [], **e}
        assert exp["kind"] in KINDS, f"{exp['name']}: unknown kind {exp['kind']}"
        assert exp["language"] in ("ky", "en"), f"{exp['name']}: language must be ky or en"
        assert exp["name"] not in seen, f"{exp['name']} is listed twice"
        assert not ((exp["lm"] or exp["onnx"]) and exp["kind"] != "nemo_ctc"), f"{exp['name']}: lm and onnx are for CTC NeMo models only"
        assert not (exp["noise_aug"] and not exp["kind"].startswith("nemo")), f"{exp['name']}: noise_aug is for NeMo models only"
        assert 0 < exp["train_fraction"] <= 1, f"{exp['name']}: train_fraction must be in (0, 1]"
        assert exp["train_fraction"] == 1 or (exp["kind"].startswith("nemo") and not exp["noise_aug"]), \
            f"{exp['name']}: train_fraction is for NeMo models without noise_aug"
        assert exp["kind"] != "w2vbert" or exp["base"] == W2VBERT_BASE, f"{exp['name']}: finetune_w2vbert.py always starts from {W2VBERT_BASE}"
        assert exp["kind"] != "w2vbert" or exp["language"] == "ky", f"{exp['name']}: finetune_w2vbert.py is Kinyarwanda only"
        seen.add(exp["name"])
        exp["epochs"], exp["patience"] = defaults["epochs"], defaults["patience"]
        exp["kind_args"] = list(defaults["nemo" if exp["kind"].startswith("nemo") else exp["kind"]])
        out.append(exp)
    return out


def manifest_dir(work, language, noisy=False, fraction=1.0):
    """NeMo manifests of a language; noisy=True: the noise-augmented copy of the train manifest (src/make_noisy_manifest.py);
    fraction < 1: a copy with that share of the train speakers (src/subset_manifest.py, learning curve)."""
    if noisy:
        return Path(work) / f"nemo_{language}_noisy"
    return Path(work) / f"nemo_{language}" if fraction == 1 else Path(work) / f"nemo_{language}_frac{round(fraction * 100)}"


def weights_path(exp, runs_dir):
    """Where the training script saves the best checkpoint."""
    run = Path(runs_dir) / exp["name"]
    return run / "best.nemo" if exp["kind"].startswith("nemo") else run / "best"


def train_command(exp, work, hub_user, quick=False):
    """The training command. quick=True: a few steps under the run name <name>-check, no wandb and no Hub upload."""
    name = exp["name"] + ("-check" if quick else "")
    common = ["--run_name", name, "--seed", str(exp["seed"]), "--patience", str(exp["patience"])]
    if exp["kind"].startswith("nemo"):
        cmd = ["src/finetune_nemo.py", *common, "--pretrained", exp["base"], "--manifests", str(manifest_dir(work, exp["language"], exp["noise_aug"], exp["train_fraction"])),
               "--model_type", "rnnt" if exp["kind"] == "nemo_rnnt" else "ctc", "--epochs", str(exp["epochs"]), "--no-progress_bar"]
        extra = ["--max_steps", "10", "--epochs", "1", "--skip_baseline", "--val_check_steps", "10"] if quick else ["--wandb"]
    elif exp["kind"] == "whisper":
        cmd = ["src/finetune_whisper.py", *common, "--base", exp["base"], "--language", exp["language"], "--epochs", str(exp["epochs"])]
        extra = (["--max_steps", "4", "--eval_steps", "2", "--max_train_clips", "32", "--max_eval_clips", "16"] if quick
                 else ["--wandb", "--hub_model_id", f"{hub_user}/{exp['name']}"])
    else:  # w2vbert
        cmd = ["src/finetune_w2vbert.py", *common, "--epochs", str(exp["epochs"])]
        extra = (["--max_steps", "4", "--eval_steps", "2", "--max_train_clips", "32", "--max_eval_clips", "16"] if quick
                 else ["--wandb", "--hub_model_id", f"{hub_user}/{exp['name']}"])
    return [sys.executable, *cmd, *exp["kind_args"], *exp["args"], *extra]


def fetch_command(exp, hub_user):
    """Download the last checkpoint of an interrupted Whisper or w2v-BERT run from the Hub (None for NeMo, which restarts)."""
    if exp["kind"] == "whisper":
        return [sys.executable, "src/finetune_whisper.py", "--run_name", exp["name"], "--base", exp["base"], "--fetch_only",
                "--hub_model_id", f"{hub_user}/{exp['name']}"]
    if exp["kind"] == "w2vbert":
        return [sys.executable, "src/finetune_w2vbert.py", "--run_name", exp["name"], "--fetch_only", "--hub_model_id", f"{hub_user}/{exp['name']}"]
    return None


def score_commands(exp, runs_dir):
    """Dev and test scoring with the same loader, decoding and scoring as every other model."""
    return [[sys.executable, "src/zero_shot.py", exp["score_as"], "--weights", str(weights_path(exp, runs_dir)), "--label", exp["name"],
             "--language", exp["language"], "--split", split, "--all", "--device", "cuda"] for split in ("validation", "test")]


def noise_eval_command(exp, runs_dir):
    """The noise evaluation of the fine-tuned weights (src/noise_eval.py: 200 stratified test clips, clean and four noise types at four SNRs)."""
    return [sys.executable, "src/noise_eval.py", exp["score_as"], "--language", exp["language"], "--weights", str(weights_path(exp, runs_dir)),
            "--label", exp["name"], "--device", "cuda"]


def lm_command(exp, runs_dir, lm_files, corpora):
    return [sys.executable, "src/lm_decode_run.py", "--language", exp["language"], "--weights", str(weights_path(exp, runs_dir)),
            "--base", exp["name"], "--lm", f"cv={lm_files['cv']}", "--lm", f"mix={lm_files['mix']}",
            "--corpus", f"cv={corpora['cv']}", "--corpus", f"mix={corpora['mix']}"]


def onnx_command(exp, runs_dir, work):
    return [sys.executable, "src/export_nemo_onnx.py", "--weights", str(weights_path(exp, runs_dir)), "--out", str(Path(work) / "onnx" / exp["name"]),
            "--language", exp["language"], "--check_clips", "50"]


def result_patterns(exp):
    """The per-clip result files of one experiment (paths below results/) for the private results repo. The summary table is not in this
    list: upload_summary merges the experiment's rows into the copy on the Hub instead of replacing it."""
    folder = "zero_shot" if exp["language"] == "ky" else f"zero_shot_{exp['language']}"
    return [f"{folder}/{exp['name']}.csv", f"{folder}/{exp['name']}-lm-*.csv", f"{folder}/validation/{exp['name']}.csv",
            f"lm_decode_{exp['language']}/*{exp['name']}*", f"noise_{exp['language']}/{exp['name']}.csv"]


def own_rows(summary, name):
    """The summary rows of one experiment: its greedy run and its language model runs (name-lm-...), not other experiments that only
    share the prefix (name-s2)."""
    return summary[(summary["model"] == name) | summary["model"].str.startswith(name + "-lm-")]


def upload_summary(api, repo_id, language, name, work):
    """Merge this experiment's summary rows into the summary table on the Hub. The local table can be older than the Hub one (a restart
    checks out the committed copy, and two workers write the same table), so it must never replace the Hub copy."""
    import tempfile

    import pandas as pd
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    import rebuild_summary
    import zero_shot

    _, summary_csv = zero_shot.output_paths(language)
    path_in_repo = f"results/{Path(summary_csv).name}"
    try:
        hub = pd.read_csv(hf_hub_download(repo_id, path_in_repo, force_download=True))
    except EntryNotFoundError:
        hub = None
    merged = rebuild_summary.merge(hub, own_rows(pd.read_csv(summary_csv), name))
    out = Path(tempfile.mkdtemp(dir=work)) / Path(summary_csv).name
    merged.to_csv(out, index=False)
    api.upload_file(path_or_fileobj=str(out), path_in_repo=path_in_repo, repo_id=repo_id, commit_message=f"{name} summary rows")


def is_public(exp):
    """Public only when the start model's licence is known."""
    return exp["base"] in BASE_LICENCES


def model_card(exp, test, dev):
    """README.md of a public model repo: what it is, data and attribution, settings, results, limits. test and dev are summary rows."""
    lang_name = {"ky": "Kinyarwanda", "en": "Rwandan English"}[exp["language"]]
    library = "nemo" if exp["kind"].startswith("nemo") else "transformers"
    weights = "best.nemo" if exp["kind"].startswith("nemo") else "the best/ folder"
    pct = lambda row, k: f"{row[k]:.1f}" if row and k in row and row[k] == row[k] else "n/a"
    cdli = exp["language"] == "ky"
    head = ["Split", "Pooled WER (%)", "CER (%)", "Per-utterance WER (%)", "Per-utterance CER (%)", "Loops"]
    lines = [f"| {name} | {pct(r, 'WER')} | {pct(r, 'CER')} | {pct(r, 'utt_WER')} | {pct(r, 'utt_CER')} | {r['loops'] if r else 'n/a'} |"
             for name, r in (("test (9 speakers)", test), ("dev (6 speakers)", dev))]
    if cdli and test:
        lines.append(f"| test, CDLI-style normaliser | {pct(test, 'WER_cdli')} | {pct(test, 'CER_cdli')} | {pct(test, 'utt_WER_cdli')} | n/a | {test['loops']} |")
    return f"""---
language:
- {'rw' if cdli else 'en'}
license: {BASE_LICENCES[exp['base']]}
library_name: {library}
pipeline_tag: automatic-speech-recognition
base_model: {exp['base']}
datasets:
- {DATASETS[exp['language']]}
tags:
- automatic-speech-recognition
- non-standard-speech
- stuttering
metrics:
- wer
- cer
---

# {exp['name']}: {lang_name} speech recognition fine-tuned on stuttered speech

[{exp['base']}](https://huggingface.co/{exp['base']}) fine-tuned on the train split of the CDLI {lang_name} non-standard speech dataset,
whose speakers are mostly young adults who stutter. Made for a research project on low-cost speech recognition for people who stutter
(Rwanda Innovation Sprint, run by CDLI). The weights are in {weights}.{(chr(10) * 2 + '**Licence:** ' + UNCONFIRMED_LICENCE) if BASE_LICENCES[exp['base']] == 'other' else ''}

## Results

Greedy decoding, one recording at a time, scored with Whisper's basic text normaliser{' (and, for comparison with the CDLI model cards, their apostrophe step)' if cdli else ''}.
Pooled WER counts all words together; per-utterance WER and CER are averages over recordings (each capped at 100%). Loops: recordings
whose output repeats itself (a Whisper failure mode); CTC models cannot loop.

| {' | '.join(head)} |
|{'---|' * len(head)}
{chr(10).join(lines)}

With only 9 test speakers, differences below about 3 WER points between two models cannot be confirmed.

## Training

- Train split only; the dev split chose the checkpoint; the test split was scored once, after training. The `extra` split was never used, and no speaker is in more than one split.
- Up to {exp['epochs']} epochs with early stopping on dev WER (patience {exp['patience']} evaluations), seed {exp['seed']}. Settings: {' '.join(exp['kind_args'] + exp['args']) or 'script defaults'}.
- Code: `scripts/molab/run_experiments.py` and `experiments/finetune.yaml` of the project repository (experiment `{exp['name']}`).

## Data and attribution

{ATTRIBUTION}

The dataset is [{DATASETS[exp['language']]}](https://huggingface.co/datasets/{DATASETS[exp['language']]}) (access is gated; accept the CDLI terms there).
It is not included in this repository and cannot be shared from it. The recordings were made in Rwanda in 2026, indoors with low noise, on a
tablet app, from picture prompts (free descriptions) and text prompts (read sentences).

## Limitations

- **Few speakers, narrow conditions.** 9 test speakers; mostly young adult men; quiet indoor recordings; read and picture-described speech, not conversation. Performance on children, other impairments, noisy places, phone audio or code-switched speech is not known.
- **Verbatim targets.** Stutter repetitions are written out in the transcripts, and models trained on them may or may not write them; blocks and prolongations are not visible in text.
- **Text prompts are easier.** The read sentences also appear in the train transcripts; picture-prompt results are the better guide for open speech.
- **Not for decisions about people.** Do not use this model to diagnose or assess any speech condition, to identify speakers, or for clinical, legal or law enforcement decisions. The CDLI terms forbid re-identifying speakers and building voices that mimic a speaker. A wrong transcript can change the meaning of what a person said: show the text to the speaker before acting on it.
"""


def summary_rows(language, name):
    """The test and dev summary rows of an experiment (None when missing)."""
    import pandas as pd

    import zero_shot

    _, summary_csv = zero_shot.output_paths(language)
    rows = pd.read_csv(summary_csv)
    pick = lambda split: rows[(rows["model"] == name) & (rows["split"].fillna("test") == split)].to_dict("records")
    test, dev = pick("test"), pick("validation")
    return (test[-1] if test else None), (dev[-1] if dev else None)


def is_done(api, repo_id):
    """True if the experiment's Hub repo exists and holds experiment.json."""
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        return DONE_FILE in api.list_repo_files(repo_id)
    except RepositoryNotFoundError:
        return False


class Runner:
    def __init__(self, work, hub_user, dry_run=False):
        self.work, self.hub_user, self.dry_run = Path(work), hub_user, dry_run
        self.secrets = [os.environ[k] for k in ("HF_TOKEN", "GITHUB_TOKEN", "WANDB_API_KEY") if k in os.environ and os.environ[k]]

    def sh(self, label, cmd):
        """Run one step, print its output as it comes (tokens hidden, progress bars dropped). Returns True on success."""
        print(f"\n===== {label} =====", flush=True)
        if self.dry_run:
            print("DRY RUN:", " ".join(str(c) for c in cmd), flush=True)
            return True
        start = time.time()
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            if "it/s]" in line or "s/it]" in line or "seem to have been set" in line:
                continue
            for s in self.secrets:
                line = line.replace(s, "<token>")
            print(line, end="", flush=True)
        ok = proc.wait() == 0
        print(f"STEP {'DONE' if ok else 'FAILED'} {label} ({(time.time() - start) / 60:.1f} min)", flush=True)
        return ok


def lm_inputs(runner, api, language, token):
    """The two KenLM binaries (from the private Hub repo) and the two corpora (rebuilt with src/lm_corpus.py), once per language."""
    from huggingface_hub import hf_hub_download

    import config
    import lm_corpus

    _, _, _, out = lm_corpus.language_paths(language)
    corpora = {"cv": out / "corpus_cv.txt", "mix": out / f"corpus_mix_w{TRAIN_WEIGHT}.txt"}
    if not all(p.exists() for p in corpora.values()):
        if not runner.sh(f"corpora {language}", [sys.executable, "src/lm_corpus.py", "--language", language, "--fetch",
                                                 "--train_weight", str(TRAIN_WEIGHT)]):
            return None, None
    repo = f"{runner.hub_user}/{LM_REPOS[language]}"
    files = {n: hf_hub_download(repo, f"{n}_5gram.bin", token=token) for n in ("cv", "mix")} if not runner.dry_run else {"cv": "cv.bin", "mix": "mix.bin"}
    return files, corpora


def prepare_repo(api, repo_id, private):
    """Create the repo with the wanted visibility, or switch an existing one to it."""
    api.create_repo(repo_id, private=private, exist_ok=True)
    if api.model_info(repo_id).private != private:
        api.update_repo_settings(repo_id, private=private)
    assert api.model_info(repo_id).private == private, f"{repo_id}: visibility is not {'private' if private else 'public'}"


def upload(api, repo_id, folder, patterns, message, private=True, path_in_repo=None):
    prepare_repo(api, repo_id, private)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, allow_patterns=patterns, commit_message=message, path_in_repo=path_in_repo)


def free_private_checkpoint(api, repo_id):
    """After a private run is done: drop the resume checkpoint (about 3 GB for Whisper with its optimizer state) and squash the history,
    since deleted files still count against the private storage limit until the history is squashed."""
    if any(f.startswith("last-checkpoint/") for f in api.list_repo_files(repo_id)):
        api.delete_folder("last-checkpoint", repo_id=repo_id, commit_message="drop the resume checkpoint (run is done)")
    api.super_squash_history(repo_id=repo_id)


def run_experiment(exp, runner, api, runs_dir, results_dir):
    """All steps of one experiment. Returns the list of failed steps (empty when everything worked)."""
    name, lang, user, failed = exp["name"], exp["language"], runner.hub_user, []
    token = os.environ["HF_TOKEN"] if "HF_TOKEN" in os.environ else None
    if exp["kind"].startswith("nemo") and not (manifest_dir(runner.work, lang) / "validation.json").exists():
        if not runner.sh(f"manifests {lang}", [sys.executable, "src/make_nemo_manifests.py", "--language", lang,
                                               "--out", str(manifest_dir(runner.work, lang)), "--splits", "train", "validation"]):
            return ["manifests"]
    if exp["noise_aug"] and not (manifest_dir(runner.work, lang, noisy=True) / "train.json").exists():
        if not runner.sh(f"noisy manifests {lang}", [sys.executable, "src/make_noisy_manifest.py", "--manifests", str(manifest_dir(runner.work, lang)),
                                                     "--out", str(manifest_dir(runner.work, lang, noisy=True))]):
            return ["noisy manifests"]
    fraction = exp["train_fraction"]
    if fraction < 1 and not (manifest_dir(runner.work, lang, fraction=fraction) / "train.json").exists():
        if not runner.sh(f"subset manifests {lang} {fraction}", [sys.executable, "src/subset_manifest.py", "--manifests",
                         str(manifest_dir(runner.work, lang)), "--out", str(manifest_dir(runner.work, lang, fraction=fraction)),
                         "--fraction", str(fraction)]):
            return ["subset manifests"]
    private = not is_public(exp)
    if not runner.dry_run:
        prepare_repo(api, f"{user}/{name}", private)  # before training, so checkpoint pushes land in a repo with the right visibility
    fetch = fetch_command(exp, user)
    if fetch:
        runner.sh(f"{name}: fetch checkpoint", fetch)  # nothing to fetch is fine: the run starts from the beginning
    if not runner.sh(f"{name}: quick check", train_command(exp, runner.work, user, quick=True)):
        return ["quick check"]
    if not runner.sh(f"{name}: train", train_command(exp, runner.work, user)):
        return ["train"]
    for cmd, split in zip(score_commands(exp, runs_dir), ("validation", "test")):
        if not runner.sh(f"{name}: score {split}", cmd):
            failed.append(f"score {split}")
    if exp["noise_eval"] and not runner.sh(f"{name}: noise evaluation", noise_eval_command(exp, runs_dir)):
        failed.append("noise evaluation")
    if exp["lm"]:
        lm_files, corpora = lm_inputs(runner, api, lang, token)
        if not (lm_files and runner.sh(f"{name}: language model", lm_command(exp, runs_dir, lm_files, corpora))):
            failed.append("language model")
    if exp["onnx"]:
        out = runner.work / "onnx" / name
        if runner.sh(f"{name}: onnx", onnx_command(exp, runs_dir, runner.work)) and not runner.dry_run:
            upload(api, f"{user}/{name}-onnx", out, ["model.onnx", "model.onnx.data", "labels.json", "check.json"], "ONNX export", private)
        elif not runner.dry_run:
            failed.append("onnx")
    if runner.dry_run:
        return failed
    run_dir = Path(runs_dir) / name
    test, dev = summary_rows(lang, name)
    if not private:
        (run_dir / "README.md").write_text(model_card(exp, test, dev))
    upload(api, f"{user}/{name}", run_dir, ["best.nemo", "best/*", "summary.json", "README.md"], "best model by validation WER, summary and card",
           private)
    upload(api, f"{user}/zero-shot-results", results_dir, result_patterns(exp), f"{name} scores", path_in_repo="results")  # private
    upload_summary(api, f"{user}/zero-shot-results", lang, name, runner.work)
    record = {"experiment": {k: v for k, v in exp.items()}, "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
              capture_output=True, text=True).stdout.strip(), "public": not private, "test": test, "dev": dev, "failed_steps": failed,
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    done = runner.work / f"{name}.{DONE_FILE}"
    done.write_text(json.dumps(record, indent=1, default=str))
    api.upload_file(path_or_fileobj=str(done), path_in_repo=DONE_FILE, repo_id=f"{user}/{name}", commit_message="experiment done")
    if private:
        free_private_checkpoint(api, f"{user}/{name}")
    return failed


def main(a):
    from huggingface_hub import HfApi

    import config

    experiments = load_experiments(a.config)
    if a.only:
        unknown = set(a.only) - {e["name"] for e in experiments}
        assert not unknown, f"not in {a.config}: {sorted(unknown)}"
        experiments = [e for e in experiments if e["name"] in a.only]
    runner = Runner(a.work, a.hub_user, a.dry_run)
    api = HfApi(token=os.environ["HF_TOKEN"] if "HF_TOKEN" in os.environ else None)
    report = {}
    for exp in experiments:
        if not a.dry_run and is_done(api, f"{a.hub_user}/{exp['name']}"):
            print(f"\nSKIP {exp['name']}: already done", flush=True)
            report[exp["name"]] = "skipped (done)"
            continue
        try:
            failed = run_experiment(exp, runner, api, config.RUNS_DIR, config.RESULTS_DIR)
        except Exception as e:  # noqa: BLE001 - one broken experiment must not stop the others
            failed = [f"error: {type(e).__name__}: {e}"]
        report[exp["name"]] = "ok" if not failed else f"failed: {failed}"
        print(f"\nEXPERIMENT {exp['name']}: {report[exp['name']]}", flush=True)
    print("\nALL FINISHED " + json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "experiments" / "finetune.yaml"))
    ap.add_argument("--work", required=True, help="folder for manifests, ONNX files and done records (for example /marimo/work)")
    ap.add_argument("--hub_user", required=True)
    ap.add_argument("--only", nargs="+", default=None, help="run only these experiment names")
    ap.add_argument("--dry_run", action="store_true", help="print the commands, run nothing, upload nothing")
    main(ap.parse_args())
