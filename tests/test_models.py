import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import models
import smoke_models

VOCAB = {0: "▁", 1: "a", 2: "b", 3: "[UNK]", 4: "<blk>"}


def test_load_vocab_reads_token_id_lines(tmp_path):
    p = tmp_path / "vocab.txt"
    p.write_text("▁ 0\na 1\n' 2\n\n<blk> 3\n", encoding="utf-8")
    assert models.load_vocab(p) == {0: "▁", 1: "a", 2: "'", 3: "<blk>"}


def test_ctc_decode_collapses_repeats_and_drops_blanks():
    # a a blank a b b -> "a", then a new "a" after a blank, then "b"
    assert models.ctc_greedy_decode([1, 1, 4, 1, 2, 2], VOCAB, blank=4) == "aab"


def test_ctc_decode_turns_word_mark_into_space():
    assert models.ctc_greedy_decode([1, 0, 2], VOCAB, blank=4) == "a b"


def test_ctc_decode_skips_special_tokens_and_strips():
    assert models.ctc_greedy_decode([0, 1, 3, 2, 0], VOCAB, blank=4) == "ab"


def test_ctc_decode_empty_and_all_blank():
    assert models.ctc_greedy_decode([], VOCAB, blank=4) == ""
    assert models.ctc_greedy_decode([4, 4, 4], VOCAB, blank=4) == ""


def test_ctc_decode_unknown_id_raises():
    with pytest.raises(KeyError):
        models.ctc_greedy_decode([99], VOCAB, blank=4)


def test_registry_entries_are_complete():
    for name, spec in models.MODELS.items():
        assert spec["family"] in models.FAMILIES, name
        assert spec["repo"] and isinstance(spec["files"], list), name
        if spec["family"] not in {"hf_w2vbert", "hf_ctc", "hf_whisper", "hf_moonshine", "nemo_ctc", "nemo_rnnt"}:  # the PyTorch model uses from_pretrained, so it lists no files
            assert spec["files"], name


def test_long_run_models_share_one_local_folder_and_only_one_is_quantized():
    fp32, int8 = models.MODELS["w2vbert-ky-ft-3ep"], models.MODELS["w2vbert-ky-ft-3ep-qint8"]
    assert fp32["repo"] == int8["repo"] and fp32["repo"].endswith("runs/w2vbert-ky-ft-3ep/best")
    assert "quantize" not in fp32 and int8["quantize"] is True


def test_saved_int8_file_is_found_only_when_it_exists(tmp_path):
    assert models.saved_int8_file(tmp_path) is None
    (tmp_path / models.INT8_FILE).write_bytes(b"x")
    assert models.saved_int8_file(tmp_path) == tmp_path / models.INT8_FILE


def test_saved_int8_registry_entry_uses_the_int8_folder_and_no_quantize_flag():
    spec = models.MODELS["w2vbert-ky-ft-3ep-int8"]
    assert spec["repo"].endswith("runs/w2vbert-ky-ft-3ep/int8") and "quantize" not in spec


def test_nemo_registry_entries_use_the_nemo_family():
    assert models.MODELS["nemo-conformer-ctc-rw"]["repo"] == "nvidia/stt_rw_conformer_ctc_large"
    assert models.MODELS["nemo-ctc-ft"]["repo"].endswith("nemo-ctc-ft/best.nemo")
    assert all(models.MODELS[n]["family"] == "nemo_ctc" and models.MODELS[n]["files"] == []
               for n in ("nemo-conformer-ctc-rw", "nemo-ctc-ft"))
    assert models.FAMILIES["nemo_ctc"] is models.NemoCtc


def test_texts_from_nemo_output_handles_every_return_type():
    class Hyp:
        def __init__(self, text):
            self.text = text

    assert models.texts_from_nemo_output([" mu muhanda ", "ni byiza"]) == ["mu muhanda", "ni byiza"]
    assert models.texts_from_nemo_output([Hyp("a b"), Hyp(" c ")]) == ["a b", "c"]
    assert models.texts_from_nemo_output((["x y"], ["other", "candidates"])) == ["x y"]  # tuple: best texts first
    assert models.texts_from_nemo_output([]) == []


def _nemo_without_loading(fake_model):
    obj = models.NemoCtc.__new__(models.NemoCtc)  # skip __init__, which needs the nemo package
    obj.model = fake_model
    return obj


def test_nemo_transcribe_writes_one_wav_per_clip_and_asks_for_no_progress_bar():
    import numpy as np
    import soundfile as sf

    seen = {}

    class Fake:
        def transcribe(self, files, batch_size, verbose=True):
            seen.update(batch_size=batch_size, verbose=verbose, durations=[sf.info(f).duration for f in files])
            return [f" text {i} " for i, _ in enumerate(files)]

    out = _nemo_without_loading(Fake()).transcribe([np.zeros(16000, dtype="float32"), np.zeros(8000, dtype="float32")])
    assert out == ["text 0", "text 1"]
    assert seen["batch_size"] == 2 and seen["verbose"] is False and seen["durations"] == [1.0, 0.5]


def test_nemo_transcribe_falls_back_for_versions_without_the_verbose_argument():
    import numpy as np

    class OldNemo:
        def transcribe(self, files, batch_size):
            return (["old style"], ["other candidates"])

    assert _nemo_without_loading(OldNemo()).transcribe([np.zeros(1600, dtype="float32")]) == ["old style"]


def test_load_model_can_replace_the_registry_repo(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen.append(paths["repo"])

    monkeypatch.setitem(models.FAMILIES, "nemo_ctc", Recorder)
    models.load_model("nemo-ctc-ft")
    models.load_model("nemo-ctc-ft", repo="/somewhere/variant.nemo")
    assert seen[0].endswith("nemo-ctc-ft/best.nemo") and seen[1] == "/somewhere/variant.nemo"


def test_w2vbert_blank_matches_vocab_file_convention():
    assert models.OnnxW2vBert.BLANK == 29


def test_unknown_model_name_raises():
    with pytest.raises(KeyError):
        models.load_model("does-not-exist")


class FakeModel:
    def transcribe(self, arrays):
        return [f"len{len(a)}" for a in arrays]


def test_run_clips_returns_text_and_time_per_clip():
    arrays = [np.zeros(10, dtype=np.float32), np.zeros(20, dtype=np.float32)]
    results = smoke_models.run_clips(FakeModel(), arrays)
    assert [t for t, _ in results] == ["len10", "len20"]
    assert all(s >= 0 for _, s in results)


def test_peak_rss_is_positive_and_plausible():
    assert 0 < smoke_models.peak_rss_gb() < 100


def test_load_model_passes_repo_threads_and_device(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen.update(paths=paths, num_threads=num_threads, device=device)

    monkeypatch.setitem(models.FAMILIES, "hf_w2vbert", Recorder)
    models.load_model("w2vbert-ky", num_threads=2, device="cpu")
    assert seen == {"paths": {"repo": "badrex/w2v-bert-2.0-kinyarwanda-asr"}, "num_threads": 2, "device": "cpu"}


def test_looks_like_loop_flags_repeated_text():
    assert models.looks_like_loop("onori, " * 40)


def test_looks_like_loop_accepts_normal_text_and_empty():
    assert not models.looks_like_loop("Ndashaka kumesa imyenda yanjye uyumunsi kuko hari izuba")
    assert not models.looks_like_loop("")


def test_whisper_registry_entries_use_hf_whisper():
    assert models.MODELS["whisper-ky-leophill"]["family"] == "hf_whisper"
    assert models.MODELS["whisper-ky-cdli"]["family"] == "hf_whisper"
    assert models.MODELS["whisper-small-cdli"]["family"] == "hf_whisper"
    assert models.HfWhisper.LANGUAGE == "sw"


def test_whisper_token_limit_is_the_whisper_default_minus_the_prompt():
    assert models.HfWhisper.MAX_NEW_TOKENS == 448 - 4


def test_load_model_passes_fp32_only_when_asked(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen.append(paths)

    monkeypatch.setitem(models.FAMILIES, "hf_whisper", Recorder)
    models.load_model("whisper-small-cdli")
    models.load_model("whisper-small-cdli", fp32=True)
    assert "fp32" not in seen[0] and seen[1]["fp32"] is True


def test_load_model_passes_the_whisper_language_of_the_registry(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen.append(paths)

    monkeypatch.setitem(models.FAMILIES, "hf_whisper", Recorder)
    models.load_model("whisper-ky-leophill")
    models.load_model("whisper-ky-cdli")
    assert seen[0]["language"] == "sn"      # leophill was trained with the Shona token
    assert "language" not in seen[1]        # CDLI models keep the Swahili default


def test_append_result_writes_header_once(tmp_path):
    path = tmp_path / "out.csv"
    row = {c: 1 for c in smoke_models.CSV_COLUMNS}
    smoke_models.append_result(path, row)
    smoke_models.append_result(path, row)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 3
    assert lines[0].split(",") == smoke_models.CSV_COLUMNS


def test_quantized_entry_is_flagged_and_shares_the_fp32_repo():
    assert models.MODELS["w2vbert-ky-qint8"]["quantize"] is True
    assert models.MODELS["w2vbert-ky-qint8"]["repo"] == models.MODELS["w2vbert-ky"]["repo"]
    assert "quantize" not in models.MODELS["w2vbert-ky"]


def test_finetuned_entry_points_at_local_best_folder(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen["paths"] = paths

    spec = models.MODELS["w2vbert-ky-ft"]
    assert spec["family"] == "hf_w2vbert" and spec["files"] == []
    assert Path(spec["repo"]).is_absolute()
    assert Path(spec["repo"]).parts[-3:] == ("runs", "w2vbert-ky-ft", "best")
    monkeypatch.setitem(models.FAMILIES, "hf_w2vbert", Recorder)
    models.load_model("w2vbert-ky-ft")
    assert seen["paths"]["repo"] == spec["repo"]


def test_load_model_passes_quantize_flag(monkeypatch):
    seen = {}

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen["paths"] = paths

    monkeypatch.setitem(models.FAMILIES, "hf_w2vbert", Recorder)
    models.load_model("w2vbert-ky-qint8")
    assert seen["paths"]["quantize"] is True


def test_quantize_linear_int8_shrinks_a_small_model_and_keeps_output_shape():
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 8)).eval()
    fp32_mb = models.weights_size_mb(net)
    q = models.quantize_linear_int8(net)
    assert models.weights_size_mb(q) < fp32_mb * 0.4  # int8 weights are about a quarter of fp32
    assert q(torch.randn(3, 256)).shape == (3, 8)


def test_weights_size_mb_counts_fp32_parameters():
    import torch

    net = torch.nn.Linear(100, 10)  # 1000 weights + 10 biases, 4 bytes each
    assert models.weights_size_mb(net) == pytest.approx(4040 / 1e6)


def test_nemo_rnnt_registry_entries_and_family():
    assert models.MODELS["nemo-rnnt-rw"]["repo"] == "nvidia/stt_rw_conformer_transducer_large"
    assert models.MODELS["nemo-rnnt-ft"]["repo"].endswith("nemo-rnnt-ft/best.nemo")
    assert all(models.MODELS[n]["family"] == "nemo_rnnt" and models.MODELS[n]["files"] == [] for n in ("nemo-rnnt-rw", "nemo-rnnt-ft"))
    assert models.FAMILIES["nemo_rnnt"] is models.NemoRnnt and issubclass(models.NemoRnnt, models.NemoCtc)
    assert models.NemoCtc.MODEL_CLASS == "EncDecCTCModelBPE" and models.NemoRnnt.MODEL_CLASS == "EncDecRNNTBPEModel"


def test_nemo_models_load_the_class_named_by_model_class(monkeypatch):
    import sys
    import types

    asked = []

    class FakeModel:
        def to(self, device):
            return self

        def eval(self):
            return self

    def loader(kind):
        class Cls:
            @staticmethod
            def restore_from(path, map_location=None):
                asked.append((kind, path))
                return FakeModel()

        return Cls

    asr = types.ModuleType("nemo.collections.asr")
    asr.models = types.SimpleNamespace(EncDecCTCModelBPE=loader("ctc"), EncDecRNNTBPEModel=loader("rnnt"))
    log = types.SimpleNamespace(setLevel=lambda level: None, ERROR=40)
    utils = types.ModuleType("nemo.utils")
    utils.logging = log
    collections, nemo = types.ModuleType("nemo.collections"), types.ModuleType("nemo")
    collections.asr, nemo.collections, nemo.utils = asr, collections, utils
    for name, module in (("nemo", nemo), ("nemo.collections", collections), ("nemo.collections.asr", asr), ("nemo.utils", utils)):
        monkeypatch.setitem(sys.modules, name, module)
    models.NemoCtc({"repo": "a.nemo"}, 1, "cpu")
    models.NemoRnnt({"repo": "b.nemo"}, 1, "cpu")
    assert asked == [("ctc", "a.nemo"), ("rnnt", "b.nemo")]


def test_english_whisper_models_decode_in_english():
    for name in ("whisper-en-cdli", "whisper-large-v3"):
        assert models.MODELS[name]["family"] == "hf_whisper" and models.MODELS[name]["language"] == "en"


ENGLISH_SWEEP = {"whisper-tiny-en": "hf_whisper", "whisper-base-en": "hf_whisper", "whisper-small-en": "hf_whisper",
                 "whisper-tiny.en": "hf_whisper", "whisper-base.en": "hf_whisper", "whisper-small.en": "hf_whisper",
                 "distil-small.en": "hf_whisper", "moonshine-tiny": "hf_moonshine", "moonshine-base": "hf_moonshine",
                 "wav2vec2-base-960h": "hf_ctc", "parakeet-ctc-0.6b": "nemo_ctc", "parakeet-tdt-0.6b-v2": "nemo_rnnt",
                 "fastconformer-ctc-en": "nemo_ctc", "whisper-small-cdli-ke-en": "hf_whisper",
                 "whisper-small-cdli-ug-en": "hf_whisper", "whisper-tiny-cdli-ke-en": "hf_whisper"}


def test_english_sweep_models_are_registered_with_a_known_family():
    for name, family in ENGLISH_SWEEP.items():
        assert models.MODELS[name]["family"] == family and family in models.FAMILIES


def test_english_sweep_models_decode_english_one_way_only():
    # Each English model has either a language token "en" or is English-only (no token), never both and never none.
    for name, spec in models.MODELS.items():
        if name in ENGLISH_SWEEP and spec["family"] in ("hf_whisper", "hf_moonshine"):
            assert ("language" in spec) != ("english_only" in spec), name
            assert "language" not in spec or spec["language"] == "en", name


def test_load_model_passes_the_english_only_flag(monkeypatch):
    seen = []

    class Recorder:
        def __init__(self, paths, num_threads, device):
            seen.append(paths)

    monkeypatch.setitem(models.FAMILIES, "hf_whisper", Recorder)
    models.load_model("whisper-tiny.en")
    models.load_model("whisper-tiny-en")
    assert seen[0]["english_only"] is True and "language" not in seen[0]
    assert seen[1]["language"] == "en" and "english_only" not in seen[1]


class FakeGenerationConfig:
    pass


class FakeSeq2Seq:
    def __init__(self):
        self.generation_config = FakeGenerationConfig()
        self.calls = []

    def to(self, *args):
        return self

    def eval(self):
        return self

    def generate(self, feats, max_new_tokens, **kwargs):
        self.calls.append((tuple(feats.shape), max_new_tokens, kwargs))
        return [[0]]


def fake_transformers(monkeypatch, seq2seq):
    """Replace transformers' Auto classes, so HfWhisper and HfMoonshine can be built without downloads."""
    import types

    import torch

    class Processor:
        feature_extractor = staticmethod(lambda a, sampling_rate, return_tensors: types.SimpleNamespace(
            input_features=torch.zeros(1, 80, 3000)))

        def __call__(self, a, sampling_rate, return_tensors):
            return types.SimpleNamespace(input_values=torch.zeros(1, len(a)))

        def batch_decode(self, ids, skip_special_tokens):
            return [" some text "]

    module = types.ModuleType("transformers")
    module.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda repo: Processor())
    module.AutoModelForSpeechSeq2Seq = types.SimpleNamespace(from_pretrained=lambda repo, **kw: seq2seq)
    monkeypatch.setitem(sys.modules, "transformers", module)


def test_english_only_whisper_gets_no_language_or_task_token(monkeypatch):
    model = FakeSeq2Seq()
    fake_transformers(monkeypatch, model)
    w = models.HfWhisper({"repo": "x", "english_only": True}, 1, "cpu")
    gc = model.generation_config
    assert not hasattr(gc, "language") and not hasattr(gc, "task")
    assert (gc.num_beams, gc.do_sample) == (1, False) and w.language == "en"


def test_multilingual_whisper_still_gets_its_language_token(monkeypatch):
    model = FakeSeq2Seq()
    fake_transformers(monkeypatch, model)
    models.HfWhisper({"repo": "x", "language": "en"}, 1, "cpu")
    models.HfWhisper({"repo": "y"}, 1, "cpu")  # the shared fake model now holds the last settings: Swahili default
    assert (model.generation_config.language, model.generation_config.task) == ("sw", "transcribe")


def test_whisper_reads_padded_features_with_the_fixed_token_limit(monkeypatch):
    model = FakeSeq2Seq()
    fake_transformers(monkeypatch, model)
    w = models.HfWhisper({"repo": "x", "language": "en"}, 1, "cpu")
    assert w.transcribe([np.zeros(16000 * 5, dtype=np.float32)]) == ["some text"]
    assert model.calls == [((1, 80, 3000), 444, {})]


def test_moonshine_reads_raw_audio_with_a_limit_that_grows_with_length(monkeypatch):
    model = FakeSeq2Seq()
    fake_transformers(monkeypatch, model)
    m = models.HfMoonshine({"repo": "x", "english_only": True}, 1, "cpu")
    m.transcribe([np.zeros(16000 * 10, dtype=np.float32), np.zeros(16000 * 25, dtype=np.float32)])
    assert [(shape, limit) for shape, limit, _ in model.calls] == [((1, 160000), 65), ((1, 400000), 162)]
    assert m.token_limit(np.zeros(100, dtype=np.float32)) == 1  # never zero for a very short clip


def test_moonshine_uses_the_loop_fix_like_whisper(monkeypatch):
    model = FakeSeq2Seq()
    fake_transformers(monkeypatch, model)
    m = models.HfMoonshine({"repo": "x", "english_only": True}, 1, "cpu")
    m.processor.batch_decode = lambda ids, skip_special_tokens: ["so so so " * 40]
    m.transcribe([np.zeros(16000 * 4, dtype=np.float32)])
    assert m.last_fixed == [True] and model.calls[1][2] == {"no_repeat_ngram_size": 4}


def test_app_onnx_entries_come_in_fp32_and_int8_pairs_from_the_same_repo():
    for base in ("nemo-ky-10ep", "nemo-ky-10ep-noise", "fastconformer-en-10ep", "fastconformer-en-10ep-noise"):
        fp32, int8 = models.MODELS[f"{base}-onnx"], models.MODELS[f"{base}-int8"]
        assert fp32["family"] == int8["family"] == "onnx_nemo_ctc" and fp32["repo"] == int8["repo"]
        assert fp32["files"] == ["model.onnx", "model.onnx.data", "labels.json"] and int8["files"] == ["model.int8.onnx", "labels.json"]


def test_onnx_nemo_ctc_opens_the_int8_file_when_it_is_listed(tmp_path, monkeypatch):
    import onnxruntime as ort

    opened = []
    monkeypatch.setattr(ort, "InferenceSession", lambda path, opts, providers: opened.append(path))
    (tmp_path / "labels.json").write_text('["a", ""]', encoding="utf-8")
    for name in ("model.onnx", "model.int8.onnx"):
        (tmp_path / name).write_bytes(b"x")
    models.OnnxNemoCtc({"model.int8.onnx": str(tmp_path / "model.int8.onnx"), "labels.json": str(tmp_path / "labels.json")}, 1, "cpu")
    models.OnnxNemoCtc({"model.onnx": str(tmp_path / "model.onnx"), "labels.json": str(tmp_path / "labels.json")}, 1, "cpu")
    assert opened == [str(tmp_path / "model.int8.onnx"), str(tmp_path / "model.onnx")]


def test_onnx_nemo_size_counts_the_int8_file_and_the_weights_file_but_not_labels(tmp_path, monkeypatch):
    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", lambda path, opts, providers: None)
    (tmp_path / "labels.json").write_text('["' + "a" * 3_000_000 + '"]', encoding="utf-8")
    (tmp_path / "model.int8.onnx").write_bytes(b"x" * 2_000_000)
    (tmp_path / "model.onnx").write_bytes(b"x" * 1_000_000)
    (tmp_path / "model.onnx.data").write_bytes(b"x" * 4_000_000)
    labels = str(tmp_path / "labels.json")
    assert models.OnnxNemoCtc({"model.int8.onnx": str(tmp_path / "model.int8.onnx"), "labels.json": labels}, 1, "cpu").size_mb() == 2
    full = {"model.onnx": str(tmp_path / "model.onnx"), "model.onnx.data": str(tmp_path / "model.onnx.data"), "labels.json": labels}
    assert models.OnnxNemoCtc(full, 1, "cpu").size_mb() == 5
