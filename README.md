# Kinyarwanda speech recognition for people who stutter

Low-cost automatic speech recognition (ASR) for stuttered Kinyarwanda and Rwandan English, and a simple app that uses it.
Built for the Rwanda Innovation Sprint run by CDLI (Centre for Digital Language Inclusion, UCL Global Disability Innovation Hub).

The app is not a diagnostic tool: it transcribes speech so a person can communicate. It does not assess or diagnose any speech condition.

## Results in brief

Test split of the CDLI datasets (9 speakers per language). WER is word error rate (lower is better); Kinyarwanda uses CDLI's scoring.

| Language | Model | Size | WER | CPU time per 15 s clip (2 threads) |
|---|---|---|---|---|
| Kinyarwanda | NeMo CTC fine-tuned, noise-trained, int8 (app) | 196 MB | 38.5 | 0.56 s |
| Kinyarwanda | w2v-BERT fine-tuned + word language model (most accurate) | 0.8 GB | 34.8 | 7.1 s |
| Kinyarwanda | CDLI Whisper large (baseline) | 6.2 GB | 39.9 | 16.7 s |
| English | FastConformer fine-tuned, noise-trained, int8 (app) | 184 MB | 26.5 | 0.19 s |
| English | CDLI Whisper large (baseline) | 6.2 GB | 23.5 | 16.1 s |

CPU times: Apple M1 Pro, one benchmark for all models (15 Nov 2026). With 9 test speakers, differences below about 3 points cannot be confirmed. Phrase mode (matching speech to a list of known phrases)
picks the right read sentence 96 to 97% of the time. The app runs on the phone itself, in the browser, and works offline:
**https://speak-easy-amber.vercel.app**. The full method, every experiment and its limits are in the [wiki pages](wiki/Home.md).

## Layout

```
web/           the installable offline web app (PWA): the model runs in the browser; deployed on Vercel
app/           the laptop app: engine.py (recognition), server.py (local web server), static/index.html, phrases/
src/           data loading, scoring, model registry (models.py), training, decoding, evaluation and export scripts
scripts/       CPU benchmark of every app model, private results sync; molab/: experiment runner and setup for molab GPU sessions
experiments/   finetune.yaml: every fine-tuning experiment, run by scripts/molab/run_experiments.py
notebooks/     molab, Kaggle and Colab runners that are still used
tests/         pytest tests (pixi run test), including the web app's JavaScript tests (tests/web/, Node.js)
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
| Use the app on a phone | open https://speak-easy-amber.vercel.app, install it, download a language once; then it works offline |
| Build and test the web app | `cd web && npm ci && npm run build && python serve.py --isolate --root dist`, then http://localhost:8090/index.html |
| Publish the web app | `cd web && npx vercel deploy --prod` (or push to `main` once Vercel is linked to GitHub) |
| Run the laptop app (offline after the first model download) | `pixi run python app/server.py`, then open http://localhost:8000 |
| Score a model on test clips | `pixi run python src/zero_shot.py <model> --n 50` (`--all` for the full split, `--language en` for English) |
| Run fine-tuning experiments on molab | `python scripts/molab/run_experiments.py --work /marimo/work --hub_user <user> --only <experiment>` |
| Compare two runs with speaker-bootstrap intervals | `pixi run python src/compare_runs.py --baseline <csv> --tuned <csv>` |
| Noise robustness | `pixi run python src/noise_eval.py <model> --language ky` (`--device cuda` on a GPU) |
| CPU speed and memory | `pixi run python src/cpu_benchmark.py <model> --threads 10 2`; all app models: `bash scripts/cpu_benchmark_all.sh` |
| Fetch or back up per-clip results (private) | read automatically by the analysis scripts; `pixi run python scripts/sync_results_to_hub.py [--upload]` |
| int8 version of an ONNX model | `pixi run python src/quantize_onnx.py <hub repo>` |
| Rebuild the phrase lists | `pixi run python src/build_phrases.py` |

Model names are the keys of `MODELS` in `src/models.py`. Trained models are on Hugging Face under `oluwagbotty`.

## Data and attribution

Data sourced from the CDLI Non-Standard Speech Dataset, Centre for Digital Language Inclusion, UCL, 2025. This project was funded by
UK International Development through the AT2030 Programme with support from Google.org.
Everyday phrases: Wikivoyage Kinyarwanda phrasebook (CC BY-SA), see `app/phrases/ATTRIBUTION.txt`.

## Rules for this repository

- Never commit audio, transcripts, tokens or API keys. Per-clip result files hold transcripts and stay local or in the private Hub repo `oluwagbotty/zero-shot-results`.
- No speaker overlap between training and evaluation. Never train on the `extra` split when reporting test or dev results.
- Never try to identify speakers, and never build voices that copy a speaker (CDLI terms).
- No diagnosis claims.
