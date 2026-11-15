# Reproduce

Commands run from the repository root. Mac commands use `pixi run`; NeMo, KenLM and training run on Linux with a GPU (molab, Kaggle or Colab).

## Machines

| Machine | Used for |
|---|---|
| MacBook Pro M1 Pro, 32 GB | Development, tests, CPU benchmarks, ONNX scoring, the app |
| molab (marimo cloud): RTX PRO 6000 Blackwell 98 GB, 20 CPU cores | All later fine-tuning, language models, noise evaluation, ONNX export |
| Kaggle (2 x T4) | Earlier w2v-BERT and NeMo fine-tunes (`notebooks/kaggle_*_unattended.ipynb`) |
| Google Colab (T4) | CDLI Whisper large reproduction |

## Setup on molab

Open a notebook that has three password boxes (Hugging Face, GitHub, Weights and Biases keys), then from a pairing session:

```
python scripts/molab/setup_env.py --work /marimo/work      # NeMo, KenLM module, ONNX tools, with torch held fixed
```

Gotchas: set `PYTHONPATH` to the repo's `src/`; files in `/marimo/work` survive restarts but installed packages do not; the wandb key must
belong to the account that owns the project.

## Fine-tuning (`experiments/finetune.yaml`, `scripts/molab/run_experiments.py`)

Every experiment is one YAML entry. The runner, per experiment: makes NeMo manifests (and the noisy copy when `noise_aug`), a quick check,
training (resuming Whisper and w2v-BERT from Hub checkpoints), dev and test scoring with `src/zero_shot.py`, optional language model
decoding, noise evaluation and ONNX export, then uploads weights (public with a model card when the start model's licence allows), scores
(private results repo) and marks the experiment done. Done experiments are skipped.

```
python scripts/molab/run_experiments.py --work /marimo/work --hub_user oluwagbotty --only nemo-ctc-ky-ft-10ep-noise
```

Settings: NeMo lr 1e-4, bf16, frozen batch norm; Whisper lr 1e-5, batch 16; w2v-BERT lr 2e-5, batch 16; up to 10 epochs, early stopping
on dev WER with patience 3.

## Scoring a model

```
pixi run python src/zero_shot.py <registry name> --all [--language en] [--split validation] [--device cpu|cuda]
pixi run python src/zero_shot.py <registry name> --weights <path or repo> --label <run name> --all   # a fine-tuned variant
pixi run python src/rebuild_summary.py --language ky       # rebuild summary rows from per-clip files
```

Per-clip files go to `results/zero_shot*/` (git-ignored); summary rows to `results/zero_shot_summary.csv` and `zero_shot_en_summary.csv`.

## Tables and their commands

| Table | Command |
|---|---|
| Comparison with intervals | `src/compare_runs.py --baseline <csv> --tuned <csv>` |
| Headline intervals and error types | `src/error_analysis.py --csvs <csv> ...` |
| Phrase mode | `src/phrase_match.py <model>` |
| System combination | `src/rover.py` |
| Spelling and spacing conventions | `src/variant_wer.py` |
| Fluent WER | `src/fluent_wer.py` |
| Language model corpora and models | `src/lm_corpus.py --fetch [--extra]`, `src/build_lm.py` (KenLM programs built by `notebooks/molab_kenlm.py`) |
| Language model decoding | `src/lm_decode_run.py --language ky --weights <best.nemo or folder> [--kind w2vbert] --base <run> --lm name=bin --corpus name=txt` |
| Noise | `src/noise_eval.py <model> --language ky [--weights <path> --label <name>] [--device cuda]` |
| Noisy training data | `src/make_noisy_manifest.py --manifests <dir> --out <dir>` |
| CPU speed | `src/cpu_benchmark.py <model> --threads 10 2 [--language en]`; every app model in one go: `caffeinate -i bash scripts/cpu_benchmark_all.sh` |
| ONNX export and int8 | `src/export_nemo_onnx.py --weights best.nemo --out <dir>`, `src/quantize_onnx.py <repo> [--upload]` |
| Code-switching | `src/code_switch.py --csvs <csv> ...` |
| Phrase lists | `src/build_phrases.py` (laptop app), `web/build_phrases.py` (web app) |
| Web app | `cd web && npm ci && npm run build`, then `python serve.py --isolate --root dist`; see [Web app](Web-App.md) |

## Private resources

Per-clip results: `oluwagbotty/zero-shot-results` (private). Scripts that read per-clip CSVs (`phrase_match`, `rover`, `error_analysis`,
`fluent_wer`, `variant_wer`, `compare_runs`, `lm_decode_run`) fetch a missing file from there by themselves (`src/results_store.py`);
`scripts/sync_results_to_hub.py` lists local per-clip files the repo lacks and uploads them with `--upload` (it refuses a public repo). Language models with train n-grams (`mix`, `big`): `oluwagbotty/kinyarwanda-ngram-lms`,
`oluwagbotty/english-ngram-lms` (private). Training curves: wandb project `kinyarwanda-nss-sprint` (numbers only).
