# Shared settings so the same scripts run on Mac, Windows (WSL2) and Colab.
# Paths are relative to the repo root, whatever the current directory is.
# Optional overrides go in .env (see .env.example): HF_HOME, HF_TOKEN.
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")



def detect_platform():
    """Return 'colab', 'kaggle' or 'local'."""
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"
    return "local"


PLATFORM = detect_platform()


def _results_dir():
    """Where results go. Kaggle: the notebook output folder. Colab: Drive if mounted (survives disconnects)."""
    if PLATFORM == "kaggle":
        return Path("/kaggle/working/results")
    if PLATFORM == "colab" and Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/cdli_results")
    return ROOT / "results"


def _runs_dir():
    """Where training runs (checkpoints) go. Colab: Drive, so a disconnect cannot lose them.
    Kaggle: /kaggle/temp, because /kaggle/working is capped at about 20 GB and checkpoints are large."""
    if PLATFORM == "kaggle":
        return Path("/kaggle/temp/runs")
    if PLATFORM == "colab" and Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/cdli_runs")
    return ROOT / "runs"


DATA_DIR = ROOT / "data"
RUNS_DIR = _runs_dir()  # created when a run starts
RESULTS_DIR = _results_dir()
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


def get_secret(name):
    """Look for a secret in the environment (.env), then Colab Secrets, then Kaggle Secrets. None if not found."""
    if name in os.environ and os.environ[name]:
        return os.environ[name]
    try:
        if PLATFORM == "colab":
            from google.colab import userdata

            return userdata.get(name)
        if PLATFORM == "kaggle":
            from kaggle_secrets import UserSecretsClient

            return UserSecretsClient().get_secret(name)
    except Exception:  # secret not set, or notebook access not enabled
        return None
    return None


def hf_login():
    """Log in with HF_TOKEN from .env, Colab Secrets or Kaggle Secrets. Falls back to a prompt."""
    from huggingface_hub import login

    token = get_secret("HF_TOKEN")
    if token:
        login(token=token)
    else:
        login()
