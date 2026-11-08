# Kinyarwanda speech recognition for people who stutter

Low-cost automatic speech recognition (ASR) for stuttered Kinyarwanda and Rwandan English, and a simple app that uses it.
Built for the Rwanda Innovation Sprint run by CDLI (Centre for Digital Language Inclusion, UCL Global Disability Innovation Hub).

The app is not a diagnostic tool: it transcribes speech so a person can communicate. It does not assess or diagnose any speech condition.

## Results in brief

Test split of the CDLI datasets (9 speakers per language). WER is word error rate (lower is better); Kinyarwanda uses CDLI's scoring.

| Language | Model | Size | WER | CPU time per 15 s clip (2 threads) |
|---|---|---|---|---|
| Kinyarwanda | NeMo CTC fine-tuned, noise-trained, int8 (app) | 196 MB | 38.5 | about 0.8 s |
| Kinyarwanda | w2v-BERT fine-tuned + word language model (most accurate) | 0.8 GB | 34.8 | 8.9 s |
| Kinyarwanda | CDLI Whisper large (baseline) | 6.2 GB | 39.9 | 17.6 s |
| English | FastConformer fine-tuned, noise-trained, int8 (app) | 184 MB | 26.5 | about 0.4 s |
| English | CDLI Whisper large (baseline) | 6.2 GB | 23.5 | 17.1 s |

With 9 test speakers, differences below about 3 points cannot be confirmed. Phrase mode (matching speech to a list of known phrases)
picks the right read sentence 96 to 97% of the time. The full method, every experiment and its limits are in the [wiki pages](wiki/Home.md).

## Layout

```
app/           the laptop app: engine.py (recognition), server.py (local web server), static/index.html, phrases/
src/           data loading, scoring, model registry (models.py), training, decoding, evaluation and export scripts
scripts/molab/ experiment runner and environment setup for molab GPU sessions
experiments/   finetune.yaml: every fine-tuning experiment, run by scripts/molab/run_experiments.py
notebooks/     molab, Kaggle and Colab runners that are still used
tests/         pytest tests (pixi run test)
results/       summary tables and analysis CSVs (no audio, no transcripts)
wiki/          detailed documentation (method, experiments, results, how to reproduce)
data/, runs/   local datasets, samples and checkpoints (git-ignored)
```

## Setup

1. Ask for access to the CDLI datasets on Hugging Face (`cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0` and the English one) and accept the terms.
2. Copy `.env.example` to `.env` and add your Hugging Face token (`HF_TOKEN`). Never commit `.env`.
3. Install [pixi](https://pixi.sh), then `pixi install` (Mac or CPU) or `pixi install -e cuda` (Linux with an NVIDIA GPU).
4. Run the tests: `pixi run test`.

NeMo does not install on the Mac; NeMo training, export and language model decoding run on Linux (molab, Kaggle or Colab).

## Common tasks

| Task | Command |
|---|---|
| Run the app (offline after the first model download) | `pixi run python app/server.py`, then open http://localhost:8000 |
| Score a model on test clips | `pixi run python src/zero_shot.py <model> --n 50` (`--all` for the full split, `--language en` for English) |
| Run fine-tuning experiments on molab | `python scripts/molab/run_experiments.py --work /marimo/work --hub_user <user> --only <experiment>` |
| Compare two runs with speaker-bootstrap intervals | `pixi run python src/compare_runs.py --baseline <csv> --tuned <csv>` |
| Noise robustness | `pixi run python src/noise_eval.py <model> --language ky` (`--device cuda` on a GPU) |
| CPU speed and memory | `pixi run python src/cpu_benchmark.py <model> --threads 10 2` |
| int8 version of an ONNX model | `pixi run python src/quantize_onnx.py <hub repo>` |
| Rebuild the phrase lists | `pixi run python src/build_phrases.py` |

Model names are the keys of `MODELS` in `src/models.py`. Trained models are on Hugging Face under `oluwagbotty`.

## Data and attribution

Data sourced from the CDLI Non-Standard Speech Dataset, Centre for Digital Language Inclusion, UCL, 2025. This project was funded by
UK International Development through the AT2030 Programme with support from Google.org.
Everyday phrases: Wikivoyage Kinyarwanda phrasebook (CC BY-SA), see `app/phrases/ATTRIBUTION.txt`.

## Rules for this repository

- Never commit audio, transcripts, tokens or API keys. Per-clip result files hold transcripts and stay local or in a private Hub repo.
- No speaker overlap between training and evaluation. Never train on the `extra` split when reporting test or dev results.
- Never try to identify speakers, and never build voices that copy a speaker (CDLI terms).
- No diagnosis claims.
