import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import check_rnnt_loss as crl


def test_make_inputs_shapes_dtypes_and_grad_flag():
    acts, targets, input_lengths, target_lengths = crl.make_inputs(batch=3, frames=10, labels=4, vocab=20)
    assert tuple(acts.shape) == (3, 10, 5, 21) and acts.requires_grad  # labels + 1 steps, vocab + 1 classes (blank)
    assert tuple(targets.shape) == (3, 4) and int(targets.max()) < 20  # no target is the blank (the last class)
    assert input_lengths.tolist() == [10, 10, 10] and target_lengths.tolist() == [4, 4, 4]
    assert targets.dtype == input_lengths.dtype == target_lengths.dtype


def test_find_nvvm_returns_the_first_library_and_the_libdevice_folder(tmp_path):
    nvvm = tmp_path / "nvidia" / "cuda_nvcc" / "nvvm"
    (nvvm / "lib64").mkdir(parents=True)
    (nvvm / "libdevice").mkdir()
    (nvvm / "lib64" / "libnvvm.so.4.0.0").write_bytes(b"x")
    (nvvm / "libdevice" / "libdevice.10.bc").write_bytes(b"x")
    assert crl.find_nvvm([str(tmp_path)]) == {"NUMBAPRO_NVVM": str(nvvm / "lib64" / "libnvvm.so.4.0.0"),
                                              "NUMBAPRO_LIBDEVICE": str(nvvm / "libdevice")}


def test_find_nvvm_leaves_out_what_it_does_not_find(tmp_path):
    (tmp_path / "libnvvm.so").write_bytes(b"x")
    assert crl.find_nvvm([str(tmp_path)]) == {"NUMBAPRO_NVVM": str(tmp_path / "libnvvm.so")}
    assert crl.find_nvvm([str(tmp_path / "nothing")]) == {}
