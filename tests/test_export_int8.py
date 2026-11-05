import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import export_int8
import models


def _tiny_model():
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC

    cfg = Wav2Vec2BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                             intermediate_size=32, feature_projection_input_dim=8, conv_depthwise_kernel_size=3)
    torch.manual_seed(0)
    return Wav2Vec2BertForCTC(cfg).eval()


def test_export_writes_the_int8_file_and_the_model_has_int8_linear_layers(tmp_path):
    from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear

    quantised = export_int8.export_int8(_tiny_model(), tmp_path)
    assert (tmp_path / models.INT8_FILE).exists()
    assert any(isinstance(m, QuantizedLinear) for m in quantised.modules())
    assert not any(type(m) is torch.nn.Linear for m in quantised.modules())  # every Linear layer was replaced


def test_saved_model_gives_the_same_output_as_the_model_that_was_saved(tmp_path):
    quantised = export_int8.export_int8(_tiny_model(), tmp_path)
    loaded = models.load_int8_model(tmp_path)
    feats = torch.randn(1, 30, 8)
    with torch.inference_mode():
        expected, got = quantised(input_features=feats).logits, loaded(input_features=feats).logits
    torch.testing.assert_close(got, expected)


def test_loaded_model_has_int8_layers_and_no_tensor_left_on_the_meta_device(tmp_path):
    from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear

    export_int8.export_int8(_tiny_model(), tmp_path)
    loaded = models.load_int8_model(tmp_path)
    assert any(isinstance(m, QuantizedLinear) for m in loaded.modules())
    assert not any(type(m) is torch.nn.Linear for m in loaded.modules())
    assert not [n for n, t in [*loaded.named_parameters(), *loaded.named_buffers()] if t.device.type == "meta"]


def test_the_saved_file_holds_plain_tensors_only_and_loads_with_weights_only(tmp_path):
    export_int8.export_int8(_tiny_model(), tmp_path)
    state = torch.load(models.saved_int8_file(tmp_path), map_location="cpu", weights_only=True)
    assert all(type(v) is torch.Tensor for v in state.values())
    assert not any(v.is_quantized for v in state.values())  # no quantisation objects, so no module scan when saving
    assert any(k.endswith(".int8_weight") and v.dtype == torch.int8 for k, v in state.items())
    assert any(k.endswith(".weight_scale") for k in state) and any(k.endswith(".weight_zero_point") for k in state)


def test_saving_does_not_depend_on_the_import_order(tmp_path, monkeypatch):
    # an import-time failure in a lazily loaded module must not break saving (it broke torch.save of quantised tensors)
    import types

    class Broken(types.ModuleType):
        def __getattr__(self, name):
            raise ModuleNotFoundError("No module named 'torchvision'")

    monkeypatch.setitem(sys.modules, "zz_broken_lazy_module", Broken("zz_broken_lazy_module"))
    export_int8.export_int8(_tiny_model(), tmp_path)
    assert (tmp_path / models.INT8_FILE).exists()


def test_export_also_saves_the_config(tmp_path):
    export_int8.export_int8(_tiny_model(), tmp_path)
    assert (tmp_path / "config.json").exists()


def test_saved_file_is_clearly_smaller_than_the_fp32_weights(tmp_path):
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC

    # wide Linear layers, like the real model, so they dominate the size (a toy model is mostly file overhead)
    cfg = Wav2Vec2BertConfig(vocab_size=8, hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                             intermediate_size=512, feature_projection_input_dim=8, conv_depthwise_kernel_size=3)
    model = Wav2Vec2BertForCTC(cfg).eval()
    fp32_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    export_int8.export_int8(model, tmp_path)
    assert (tmp_path / models.INT8_FILE).stat().st_size < 0.7 * fp32_bytes


def test_file_mb_rounds_to_megabytes(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"0" * 2_500_000)
    assert export_int8.file_mb(f) == 2 or export_int8.file_mb(f) == 3  # 2.5 MB rounds either way
