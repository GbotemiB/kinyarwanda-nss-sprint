# Quick check that NeMo's RNN-T loss runs on this GPU (a forward and a backward pass on tiny random tensors, a few seconds).
# The loss (warprnnt_numba) compiles GPU kernels with numba, which needs the CUDA library libnvvm. On molab it was missing and the
# first training step crashed ("libNVVM cannot be found"). Run this before any data export or training, so a missing library shows at once.
# Usage: python src/check_rnnt_loss.py        (exit code 0: the loss works)
#        python src/check_rnnt_loss.py --find  (print the paths of libnvvm and libdevice that pip packages brought, as shell variables)
import argparse
import glob
import os
import sys


def make_inputs(batch=2, frames=12, labels=5, vocab=30, device="cpu"):
    """Random joint outputs (batch, frames, labels + 1, vocab + 1; the extra class is the blank) and matching targets and lengths."""
    import torch

    torch.manual_seed(0)
    acts = torch.randn(batch, frames, labels + 1, vocab + 1, device=device).requires_grad_()
    targets = torch.randint(0, vocab, (batch, labels), device=device, dtype=torch.long)
    input_lengths = torch.full((batch,), frames, device=device, dtype=torch.long)
    target_lengths = torch.full((batch,), labels, device=device, dtype=torch.long)
    return acts, targets, input_lengths, target_lengths


def find_nvvm(search_dirs):
    """The first libnvvm shared library and the first libdevice bitcode file under the given folders (for example site-packages),
    as {"NUMBAPRO_NVVM": path, "NUMBAPRO_LIBDEVICE": folder}. A key is missing when its file is not found."""
    found = {}
    for folder in search_dirs:
        libs = sorted(glob.glob(os.path.join(folder, "**", "libnvvm.so*"), recursive=True))
        devices = sorted(glob.glob(os.path.join(folder, "**", "libdevice*.bc"), recursive=True))
        if libs and "NUMBAPRO_NVVM" not in found:
            found["NUMBAPRO_NVVM"] = libs[0]
        if devices and "NUMBAPRO_LIBDEVICE" not in found:
            found["NUMBAPRO_LIBDEVICE"] = os.path.dirname(devices[0])
    return found


def check_loss():
    import torch
    from nemo.collections.asr.losses.rnnt import RNNTLoss

    assert torch.cuda.is_available(), "no GPU"
    acts, targets, input_lengths, target_lengths = make_inputs(device="cuda")
    loss_fn = RNNTLoss(num_classes=acts.shape[-1] - 1, reduction="mean_batch", loss_name="warprnnt_numba")
    loss = loss_fn(log_probs=acts, targets=targets, input_lengths=input_lengths, target_lengths=target_lengths)
    loss.backward()
    assert torch.isfinite(loss).all() and torch.isfinite(acts.grad).all(), "the RNN-T loss or its gradient is not finite"
    print(f"RNN-T loss check passed: loss {float(loss):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--find", action="store_true")
    if ap.parse_args().find:
        for key, value in find_nvvm([p for p in sys.path if p]).items():
            print(f"{key}={value}")
    else:
        check_loss()
