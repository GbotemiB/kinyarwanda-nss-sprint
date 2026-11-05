# Probe for molab (marimo cloud notebooks): what machine do we get, and can it run our fine-tuning?
# It only reads and prints. It installs nothing and writes nothing. No secrets are printed.
# How to use: open this file in molab, run all cells, then copy the text of the LAST cell and send it back.
# Optional: if molab lets you set an environment variable or secret named GITHUB_TOKEN, the repo check also tries
# to reach the private repo. Without it, that check is skipped.
import marimo

__generated_with = "0.17.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import os
    import platform
    import re
    import shutil
    import subprocess
    import sys
    import time
    import urllib.request

    return mo, os, platform, re, shutil, subprocess, sys, time, urllib


@app.cell
def _(subprocess):
    def run(cmd, timeout=60):
        """The text a command printed (output and errors), or the reason it could not run."""
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except Exception as error:
            return f"could not run {cmd[0]}: {error}"
        return (done.stdout + done.stderr).strip()

    return (run,)


@app.cell
def _(os, platform, re, shutil, sys):
    def read_file(path):
        try:
            return open(path).read().strip()
        except OSError:
            return "not readable"

    _meminfo = read_file("/proc/meminfo")
    _total = re.search(r"MemTotal:\s+(\d+) kB", _meminfo)
    _free = re.search(r"MemAvailable:\s+(\d+) kB", _meminfo)
    _limit = read_file("/sys/fs/cgroup/memory.max")  # the container limit, when there is one
    _disk_root, _disk_here = shutil.disk_usage("/"), shutil.disk_usage(os.getcwd())
    system_text = "\n".join([
        f"python: {sys.version.split()[0]} | {platform.platform()}",
        f"cpu cores: {os.cpu_count()}",
        f"RAM in /proc/meminfo: total {int(_total[1]) / 1e6:.1f} GB, available {int(_free[1]) / 1e6:.1f} GB" if _total and _free else "RAM: /proc/meminfo not readable",
        f"container memory limit (cgroup): {_limit}",
        f"disk free: / {_disk_root.free / 1e9:.0f} GB, working folder {_disk_here.free / 1e9:.0f} GB (cwd {os.getcwd()})",
    ])
    return read_file, system_text


@app.cell
def _(run, shutil):
    _lines = []
    if shutil.which("nvidia-smi"):
        _lines.append(run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv"]))
    else:
        _lines.append("nvidia-smi: not found (no NVIDIA GPU, or no driver in this container)")
    try:
        import torch

        _lines.append(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()} | devices: {torch.cuda.device_count()}")
        for _i in range(torch.cuda.device_count()):
            _p = torch.cuda.get_device_properties(_i)
            _lines.append(f"  gpu {_i}: {_p.name}, {_p.total_memory / 1e9:.1f} GB, compute capability {_p.major}.{_p.minor}")
    except ImportError:
        _lines.append("torch: not installed (pip install would be needed)")
    gpu_text = "\n".join(_lines)
    return (gpu_text,)


@app.cell
def _(time, urllib):
    def check_url(url, timeout=15):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as reply:
                return f"ok (status {reply.status})"
        except Exception as error:
            return f"failed: {type(error).__name__}: {error}"

    def download_speed(url, megabytes=20, timeout=60):
        """MB/s for the first few megabytes of a public file (a range request, nothing is saved)."""
        request = urllib.request.Request(url, headers={"Range": f"bytes=0-{megabytes * 1024 * 1024 - 1}"})
        start = time.time()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                size = len(reply.read())
        except Exception as error:
            return f"failed: {type(error).__name__}: {error}"
        return f"{size / 1e6 / (time.time() - start):.1f} MB/s ({size / 1e6:.0f} MB in {time.time() - start:.1f} s)"

    _model = "https://huggingface.co/nvidia/stt_rw_conformer_ctc_large/resolve/main/stt_rw_conformer_ctc_large.nemo"
    network_text = "\n".join([
        f"huggingface.co: {check_url('https://huggingface.co')}",
        f"github.com: {check_url('https://github.com')}",
        f"pypi.org: {check_url('https://pypi.org/simple/pip/')}",
        f"download speed from the Hugging Face CDN: {download_speed(_model)}",
    ])
    return (network_text,)


@app.cell
def _(run, shutil, sys):
    _tools = {name: shutil.which(name) or "not found" for name in ("git", "ffmpeg", "uv", "pip")}
    _has_pip = run([sys.executable, "-m", "pip", "--version"]).startswith("pip")
    _dry = run([sys.executable, "-m", "pip", "install", "--dry-run", "jiwer"]).splitlines() if _has_pip else []
    tools_text = "\n".join([
        *[f"{name}: {path}" for name, path in _tools.items()],
        "pip install dry run (jiwer): " + (_dry[-1] if _dry else "this Python has no pip module"),
    ])
    return (tools_text,)


@app.cell
def _(os, run):
    if "GITHUB_TOKEN" in os.environ:
        _token = os.environ["GITHUB_TOKEN"]
        _out = run(["git", "ls-remote", "--heads", f"https://{_token}@github.com/GbotemiB/kinyarwanda-nss-sprint.git", "feat/nemo-kaggle"])
        repo_text = "private repo: " + (_out.replace(_token, "<token>") or "reached it, but the branch was not listed")
    else:
        repo_text = "private repo: skipped (no GITHUB_TOKEN in the environment)"
    return (repo_text,)


@app.cell
def _(gpu_text, mo, network_text, repo_text, system_text, tools_text):
    report = "\n\n".join([f"== machine ==\n{system_text}", f"== gpu ==\n{gpu_text}", f"== network ==\n{network_text}",
                          f"== tools ==\n{tools_text}", f"== repo ==\n{repo_text}"])
    mo.md(f"Copy everything in this box and send it back:\n\n```text\n{report}\n```")
    return


if __name__ == "__main__":
    app.run()
