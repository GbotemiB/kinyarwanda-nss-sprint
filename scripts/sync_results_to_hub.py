# Lists the per-clip result CSVs on this machine that the private results repo (oluwagbotty/zero-shot-results) does not have yet,
# and uploads them with --upload. Per-clip files hold test and dev transcripts, so they live only in git-ignored folders here and
# in that PRIVATE repo; the upload refuses to run if the repo is not private.
# Usage: pixi run python scripts/sync_results_to_hub.py            (list only)
#        pixi run python scripts/sync_results_to_hub.py --upload   (upload the missing files, one commit)
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import results_store  # noqa: E402


def private_csvs(root=ROOT):
    """Per-clip CSVs under results/ that git ignores (the transcripts), as repo-relative POSIX paths."""
    csvs = sorted(p.relative_to(root).as_posix() for p in (root / "results").rglob("*.csv"))
    if not csvs:
        return []
    ignored = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(csvs), capture_output=True, text=True, cwd=root)
    return sorted(set(ignored.stdout.split()))


def missing_on_hub(local, hub_files):
    """Local files that the Hub repo has under neither layout."""
    hub = set(hub_files)
    return [f for f in local if not any(name in hub for name, _ in results_store.hub_candidates(f))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="upload the missing files (default: only list them)")
    a = ap.parse_args()
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=config.get_secret("HF_TOKEN"))
    local = private_csvs()
    missing = missing_on_hub(local, api.list_repo_files(results_store.REPO))
    size = sum((ROOT / f).stat().st_size for f in missing) / 1e6
    print(f"{len(local)} private per-clip CSVs here; {len(missing)} not in {results_store.REPO} ({size:.1f} MB)")
    for f in missing:
        print("  ", f)
    if a.upload and missing:
        if not api.model_info(results_store.REPO).private:
            sys.exit(f"{results_store.REPO} is not private: refusing to upload transcripts")
        ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(ROOT / f)) for f in missing]
        api.create_commit(results_store.REPO, ops, commit_message=f"Add {len(ops)} per-clip result files from the local results folder")
        print(f"uploaded {len(ops)} files")
