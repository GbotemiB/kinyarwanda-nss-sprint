# Kinyarwanda Stuttering ASR

Low-cost automatic speech recognition (ASR) for stuttered Kinyarwanda speech. Part of the Rwanda Innovation Sprint run by CDLI (Centre for Digital Language Inclusion). Full project context is in `CLAUDE.md`.

## Layout

```
CLAUDE.md      project context
src/           config.py and scripts (explore, analyse, baseline; later zero-shot comparison, fine-tuning)
notebooks/     Colab runners
tests/         tests
results/       metrics and predictions as CSV (no audio)
data/          local dataset files (git-ignored)
docs/          sprint documents (git-ignored for now)
.env           secrets (git-ignored); copy from .env.example
```

Run scripts from the repo root, for example `python src/baseline_ky_nss.py`. They use paths like `results/...` relative to the root.

## Setup

1. Copy `.env.example` to `.env` and add your Hugging Face token and CDLI API key.
2. Install [pixi](https://pixi.sh), then run `pixi install` (Mac and CPU) or `pixi install -e cuda` (Linux or WSL2 with an NVIDIA GPU).
3. Run the tests: `pixi run test` (or `pixi run -e cuda test`).
4. Run scripts with `pixi run python src/<script>.py` (add `-e cuda` on the GPU machine).
5. Colab: pixi is not used. Run `pip install -r requirements.txt` (PyTorch is already installed there).

Shared settings (paths, device choice, Hugging Face login) are in `src/config.py`.

### Mac (Apple Silicon)
Set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Use for development, small-sample tests and CPU speed tests.

### Windows (NVIDIA GPU)
Use WSL2 with Ubuntu. Clone the repo inside Ubuntu (`~/`), not under `/mnt/c`. Install the NVIDIA driver on Windows only.

### Zero-shot evaluation
`pixi run python src/zero_shot.py <model> --n 50` scores a model on 50 test clips spread over the speakers (`--all` for the full split). It is resumable: finished clips are kept in `results/zero_shot/<model>.csv`. Models: `omni-300m-int8`, `w2vbert-ky`, `whisper-ky-cdli`, `whisper-ky-leophill`.

### Google Colab and Kaggle
Use `notebooks/colab_kaggle_zero_shot.ipynb` (works on both). On Kaggle turn Internet on and add the secrets `HF_TOKEN` and `GITHUB_TOKEN`.

### Google Colab (details)
Clone the repo, install requirements, and save results and the Hugging Face cache to Google Drive. Copy the results CSV back to `results/`.

## Rules

- Do not commit audio, tokens or API keys.
- No speaker overlap between training and evaluation. Do not train on `extra` when reporting `test` or `dev` results.
- Do not try to identify speakers.
- No diagnosis claims.
