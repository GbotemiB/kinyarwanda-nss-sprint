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


def load_experiments(path):
    """The experiments of the YAML file with the defaults filled in. Checks names, kinds and languages before anything runs."""
    cfg = yaml.safe_load(Path(path).read_text())
    defaults, out, seen = cfg["defaults"], [], set()
    for e in cfg["experiments"]:
        exp = {"seed": 42, "lm": False, "onnx": False, "args": [], **e}
        assert exp["kind"] in KINDS, f"{exp['name']}: unknown kind {exp['kind']}"
        assert exp["language"] in ("ky", "en"), f"{exp['name']}: language must be ky or en"
        assert exp["name"] not in seen, f"{exp['name']} is listed twice"
        assert not ((exp["lm"] or exp["onnx"]) and exp["kind"] != "nemo_ctc"), f"{exp['name']}: lm and onnx are for CTC NeMo models only"
        assert exp["kind"] != "w2vbert" or exp["base"] == W2VBERT_BASE, f"{exp['name']}: finetune_w2vbert.py always starts from {W2VBERT_BASE}"
        assert exp["kind"] != "w2vbert" or exp["language"] == "ky", f"{exp['name']}: finetune_w2vbert.py is Kinyarwanda only"
        seen.add(exp["name"])
        exp["epochs"], exp["patience"] = defaults["epochs"], defaults["patience"]
        exp["kind_args"] = list(defaults["nemo" if exp["kind"].startswith("nemo") else exp["kind"]])
        out.append(exp)
    return out


def manifest_dir(work, language):
    return Path(work) / f"nemo_{language}"


def weights_path(exp, runs_dir):
    """Where the training script saves the best checkpoint."""
    run = Path(runs_dir) / exp["name"]
    return run / "best.nemo" if exp["kind"].startswith("nemo") else run / "best"


def train_command(exp, work, hub_user, quick=False):
    """The training command. quick=True: a few steps under the run name <name>-check, no wandb and no Hub upload."""
    name = exp["name"] + ("-check" if quick else "")
    common = ["--run_name", name, "--seed", str(exp["seed"]), "--patience", str(exp["patience"])]
    if exp["kind"].startswith("nemo"):
        cmd = ["src/finetune_nemo.py", *common, "--pretrained", exp["base"], "--manifests", str(manifest_dir(work, exp["language"])),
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


def lm_command(exp, runs_dir, lm_files, corpora):
    return [sys.executable, "src/lm_decode_run.py", "--language", exp["language"], "--weights", str(weights_path(exp, runs_dir)),
            "--base", exp["name"], "--lm", f"cv={lm_files['cv']}", "--lm", f"mix={lm_files['mix']}",
            "--corpus", f"cv={corpora['cv']}", "--corpus", f"mix={corpora['mix']}"]


def onnx_command(exp, runs_dir, work):
    return [sys.executable, "src/export_nemo_onnx.py", "--weights", str(weights_path(exp, runs_dir)), "--out", str(Path(work) / "onnx" / exp["name"]),
            "--language", exp["language"], "--check_clips", "50"]


def result_patterns(exp):
    """The result files of one experiment (paths below results/) for the private results repo."""
    folder = "zero_shot" if exp["language"] == "ky" else f"zero_shot_{exp['language']}"
    summary = "zero_shot_summary.csv" if exp["language"] == "ky" else f"zero_shot_{exp['language']}_summary.csv"
    return [f"{folder}/{exp['name']}.csv", f"{folder}/{exp['name']}-lm-*.csv", f"{folder}/validation/{exp['name']}.csv", summary,
            f"lm_decode_{exp['language']}/*{exp['name']}*"]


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


def upload(api, repo_id, folder, patterns, message):
    api.create_repo(repo_id, private=True, exist_ok=True)
    assert api.model_info(repo_id).private, f"{repo_id} is public: nothing uploaded"
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, allow_patterns=patterns, commit_message=message)


def run_experiment(exp, runner, api, runs_dir, results_dir):
    """All steps of one experiment. Returns the list of failed steps (empty when everything worked)."""
    import pandas as pd

    import zero_shot

    name, lang, user, failed = exp["name"], exp["language"], runner.hub_user, []
    token = os.environ["HF_TOKEN"] if "HF_TOKEN" in os.environ else None
    if exp["kind"].startswith("nemo") and not (manifest_dir(runner.work, lang) / "validation.json").exists():
        if not runner.sh(f"manifests {lang}", [sys.executable, "src/make_nemo_manifests.py", "--language", lang,
                                               "--out", str(manifest_dir(runner.work, lang)), "--splits", "train", "validation"]):
            return ["manifests"]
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
    if exp["lm"]:
        lm_files, corpora = lm_inputs(runner, api, lang, token)
        if not (lm_files and runner.sh(f"{name}: language model", lm_command(exp, runs_dir, lm_files, corpora))):
            failed.append("language model")
    if exp["onnx"]:
        out = runner.work / "onnx" / name
        if runner.sh(f"{name}: onnx", onnx_command(exp, runs_dir, runner.work)) and not runner.dry_run:
            upload(api, f"{user}/{name}-onnx", out, ["model.onnx", "model.onnx.data", "labels.json", "check.json"], "ONNX export")
        elif not runner.dry_run:
            failed.append("onnx")
    if runner.dry_run:
        return failed
    run_dir = Path(runs_dir) / name
    upload(api, f"{user}/{name}", run_dir, ["best.nemo", "best/*", "summary.json"], "best model by validation WER and its summary")
    upload(api, f"{user}/zero-shot-results", results_dir, result_patterns(exp), f"{name} scores")
    _, summary_csv = zero_shot.output_paths(lang)
    rows = pd.read_csv(summary_csv)
    test = rows[(rows["model"] == name) & (rows["split"].fillna("test") == "test")].to_dict("records")
    record = {"experiment": {k: v for k, v in exp.items()}, "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
              capture_output=True, text=True).stdout.strip(), "test": test[-1] if test else None, "failed_steps": failed,
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    done = runner.work / f"{name}.{DONE_FILE}"
    done.write_text(json.dumps(record, indent=1, default=str))
    api.upload_file(path_or_fileobj=str(done), path_in_repo=DONE_FILE, repo_id=f"{user}/{name}", commit_message="experiment done")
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
