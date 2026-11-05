# Build word n-gram language models with KenLM (lmplz) and compare them on the cleaned dev transcripts (perplexity, lower is better).
# The language model is for CTC output: it pushes the text toward the spellings and word splits of the training text.
# Needs the KenLM programs lmplz, build_binary and query (built on molab by notebooks/molab_kenlm.py). Dev transcripts are used only to compare
# models here. Test transcripts are never read by this script.
# Usage: python src/build_lm.py --kenlm_bin DIR --corpus data/lm_text/corpus_mix_w20.txt --dev data/lm_text/dev_refs.txt --out_dir DIR --name mix [--orders 3 4 5]
import argparse
import os
import re
import subprocess
import time
from pathlib import Path


def prune_list(order):
    """Pruning counts for lmplz --prune: keep all unigrams and bigrams, drop n-grams of order 3 and above that occur once (smaller model)."""
    assert order >= 2, "order must be at least 2"
    return [0, 0] + [1] * (order - 2)


def lmplz_command(lmplz, order, tmp_dir, memory="30%"):
    """The lmplz command. The corpus goes in on standard input and the ARPA text comes out on standard output.
    --discount_fallback lets small corpora (a few thousand lines) work, where some smoothing counts are zero."""
    return [str(lmplz), "-o", str(order), "--prune", *[str(n) for n in prune_list(order)], "-S", memory, "-T", str(tmp_dir),
            "--discount_fallback"]


def build_binary_command(build_binary, arpa, binary):
    """Convert the ARPA text to KenLM's fast trie binary."""
    return [str(build_binary), "trie", str(arpa), str(binary)]


def parse_query_summary(text):
    """Perplexity with and without out-of-vocabulary words, the OOV count and the token count from `query -v summary` output."""
    found = {}
    for key, pattern in (("ppl_with_oov", r"Perplexity including OOVs:\s+([\d.eE+-]+)"), ("ppl_without_oov", r"Perplexity excluding OOVs:\s+([\d.eE+-]+)"),
                         ("oovs", r"^OOVs:\s+(\d+)"), ("tokens", r"^Tokens:\s+(\d+)")):
        match = re.search(pattern, text, re.MULTILINE)  # the line start matters: "Perplexity including OOVs:" also holds "OOVs:"
        assert match, f"{key} not found in the query output:\n{text}"
        found[key] = float(match[1])
    return found


def library_env(lib_dir):
    """The environment for the KenLM programs, with the folder of their shared libraries (Boost) on the library path."""
    env = dict(os.environ)
    if lib_dir:
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else str(lib_dir)
    return env


def run_to_file(command, source, target, env):
    with open(source, "rb") as stdin, open(target, "wb") as stdout:
        subprocess.run(command, stdin=stdin, stdout=stdout, check=True, env=env)


def build_one(bins, corpus, dev, out_dir, name, order, env, memory="30%"):
    """Build one model (ARPA and binary) and its dev perplexity. Returns a result row."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    arpa, binary = out_dir / f"{name}_{order}gram.arpa", out_dir / f"{name}_{order}gram.bin"
    start = time.time()
    run_to_file(lmplz_command(Path(bins) / "lmplz", order, tmp_dir, memory), corpus, arpa, env)
    subprocess.run(build_binary_command(Path(bins) / "build_binary", arpa, binary), check=True, env=env)
    with open(dev, "rb") as stdin:
        done = subprocess.run([str(Path(bins) / "query"), "-v", "summary", str(binary)], stdin=stdin, capture_output=True, text=True, check=True, env=env)
    row = {"name": name, "order": order, **parse_query_summary(done.stdout + done.stderr), "binary_mb": round(binary.stat().st_size / 1e6),
           "arpa_mb": round(arpa.stat().st_size / 1e6), "seconds": round(time.time() - start)}
    arpa.unlink()  # the ARPA text is large and the binary has everything
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kenlm_bin", required=True, help="folder with lmplz, build_binary and query")
    ap.add_argument("--lib_dir", default=None, help="folder with the shared libraries of the KenLM programs (Boost), if not on the system path")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--dev", required=True, help="cleaned dev transcripts, one per line (only for comparing models)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--orders", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--memory", default="30%")
    a = ap.parse_args()
    env = library_env(a.lib_dir)
    for order in a.orders:
        row = build_one(a.kenlm_bin, a.corpus, a.dev, a.out_dir, a.name, order, env, a.memory)
        print(row, flush=True)


if __name__ == "__main__":
    main()
