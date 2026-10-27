# Shared settings so the same scripts run on Mac, Windows (WSL2) and Colab.
# Paths are relative to the repo root, whatever the current directory is.
# Optional overrides go in .env (see .env.example): HF_HOME, HF_TOKEN.
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

KY_REPO = "cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0"
EN_REPO = "cdli/rwandan_english_nonstandard_speech_v1.0"
REPOS = {"ky": KY_REPO, "en": EN_REPO}
# Whisper language codes. Kinyarwanda is decoded as Swahili, like CDLI does (see CLAUDE.md section 5).
WHISPER_LANGUAGE = {"ky": "sw", "en": "en"}


def get_device():
    """Return 'cuda', 'mps' or 'cpu'."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        return "mps"
    return "cpu"


def hf_login():
    """Log in with HF_TOKEN from .env or the environment. Falls back to a prompt."""
    from huggingface_hub import login

    if "HF_TOKEN" in os.environ and os.environ["HF_TOKEN"]:
        login(token=os.environ["HF_TOKEN"])
    else:
        login()
