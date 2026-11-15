# Per-clip result CSVs hold test and dev transcripts, so they are git-ignored (CDLI terms: the transcripts must not be shared) and
# kept in the private Hugging Face repo oluwagbotty/zero-shot-results. local_csv() returns the local file, and downloads it from that
# repo when it is missing (a fresh clone, another machine). The repo has two layouts: "results/zero_shot/x.csv" (mirrors this repo)
# and the older "zero_shot/x.csv" (paths without "results/"); both are tried.
# scripts/sync_results_to_hub.py lists (and, when asked, uploads) local per-clip files that the private repo does not have yet.
from pathlib import Path

import config

REPO = "oluwagbotty/zero-shot-results"


def repo_path(path):
    """The file's path relative to the repo root, as a POSIX string. Raises ValueError for files outside the repo."""
    p = Path(path)
    p = (p if p.is_absolute() else Path.cwd() / p).resolve()
    return p.relative_to(config.ROOT.resolve()).as_posix()


def hub_candidates(rel):
    """(name in the Hub repo, local folder to download into) pairs, in the order they are tried."""
    pairs = [(rel, config.ROOT)]
    if rel.startswith("results/"):
        pairs.append((rel[len("results/"):], config.ROOT / "results"))
    return pairs


def local_csv(path, download=None):
    """Path of a per-clip CSV on this machine, downloaded from the private results repo if it is not here yet."""
    p = Path(path)
    if p.exists():
        return p
    rel = repo_path(p)
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(name, local_dir):
            return hf_hub_download(REPO, name, local_dir=str(local_dir), token=config.get_secret("HF_TOKEN"))
    tried = []
    for name, local_dir in hub_candidates(rel):
        try:
            got = Path(download(name, local_dir))
            print(f"fetched {name} from the private repo {REPO}")
            return got
        except Exception as error:  # not in the repo under this name (or no access): try the next layout
            tried.append(f"{name} ({type(error).__name__})")
    raise FileNotFoundError(f"{path} is not on this machine and not in {REPO} (tried {', '.join(tried)}). "
                            "If it exists on another machine, upload it with scripts/sync_results_to_hub.py --upload.")
