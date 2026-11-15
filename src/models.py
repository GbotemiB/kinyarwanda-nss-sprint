# Registry of the small ASR models we test, with one loader and one transcribe() per model.
# Every model object has: transcribe(list of 16 kHz mono float32 arrays) -> list of str.
# Heavy imports (onnxruntime, sherpa_onnx) happen inside the loaders, so this file imports fast.
import zlib
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

import config

SR = 16000
ROOT = Path(__file__).resolve().parent.parent

# family: which loader class to use. files: the only files we download from the repo.
MODELS = {
    "omni-300m-int8": {
        "family": "sherpa_omnilingual",
        "repo": "csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12",
        "files": ["model.int8.onnx", "tokens.txt"],
    },
    "w2vbert-ky": {
        "family": "hf_w2vbert",
        "repo": "badrex/w2v-bert-2.0-kinyarwanda-asr",
        "files": [],  # loaded with from_pretrained (2.3 GB, fp32)
    },
    "w2vbert-ky-ft": {
        "family": "hf_w2vbert",
        "repo": str(ROOT / "runs" / "w2vbert-ky-ft" / "best"),  # our fine-tuned copy, a local folder (git-ignored)
        "files": [],
    },
    "w2vbert-ky-ft-3ep": {
        "family": "hf_w2vbert",
        "repo": str(ROOT / "runs" / "w2vbert-ky-ft-3ep" / "best"),  # long run, from the Hub repo oluwagbotty/w2vbert-ky-ft-3ep (git-ignored)
        "files": [],
    },
    "w2vbert-ky-ft-3ep-qint8": {
        "family": "hf_w2vbert",
        "repo": str(ROOT / "runs" / "w2vbert-ky-ft-3ep" / "best"),
        "files": [],
        "quantize": True,  # PyTorch dynamic int8 on the Linear layers, CPU only
    },
    "w2vbert-ky-ft-3ep-int8": {
        "family": "hf_w2vbert",
        "repo": str(ROOT / "runs" / "w2vbert-ky-ft-3ep" / "int8"),  # saved int8 model, made by src/export_int8.py (git-ignored)
        "files": [],
    },
    "nemo-conformer-ctc-rw": {
        "family": "nemo_ctc",
        "repo": "nvidia/stt_rw_conformer_ctc_large",  # NeMo Conformer-CTC, about 120M parameters, 2,000 h of Kinyarwanda (zero-shot)
        "files": [],
    },
    "nemo-ctc-ft": {
        "family": "nemo_ctc",
        "repo": str(config.RUNS_DIR / "nemo-ctc-ft" / "best.nemo"),  # our fine-tuned copy, made by src/finetune_nemo.py
        "files": [],
    },
    "nemo-rnnt-rw": {
        "family": "nemo_rnnt",
        "repo": "nvidia/stt_rw_conformer_transducer_large",  # NeMo Conformer-Transducer (RNN-T), about 120M parameters, same data as the CTC model
        "files": [],
    },
    "nemo-rnnt-ft": {
        "family": "nemo_rnnt",
        "repo": str(config.RUNS_DIR / "nemo-rnnt-ft" / "best.nemo"),  # our fine-tuned copy, made by src/finetune_nemo.py --model_type rnnt
        "files": [],
    },
    "w2vbert-ky-qint8": {
        "family": "hf_w2vbert",
        "repo": "badrex/w2v-bert-2.0-kinyarwanda-asr",
        "files": [],
        "quantize": True,  # PyTorch dynamic int8 on the Linear layers, CPU only
    },
    "whisper-ky-leophill": {
        "family": "hf_whisper",
        "repo": "leophill/whisper-large-v3-sn-kinyarwanda",  # full large-v3 (32 decoder layers), 6.2 GB
        "files": [],
        "language": "sn",  # trained with the Shona token as a stand-in for Kinyarwanda (model card), not Swahili
    },
    "whisper-ky-cdli": {
        "family": "hf_whisper",
        "repo": "cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0",  # CDLI baseline, 6.2 GB
        "files": [],
    },
    "whisper-en-cdli": {
        "family": "hf_whisper",
        "repo": "cdli/whisper-large-v3_finetuned_rwandan_english_nonstandard_speech_v1.0",  # CDLI English baseline, 6.2 GB
        "files": [],
        "language": "en",
    },
    "whisper-tiny-en": {
        "family": "hf_whisper",
        "repo": "openai/whisper-tiny",  # 39M, multilingual tiny decoded in English (plumbing checks and the small-model sweep)
        "files": [],
        "language": "en",
    },
    "whisper-large-v3": {
        "family": "hf_whisper",
        "repo": "openai/whisper-large-v3",  # the unadapted base model (CDLI's English "unadapted" row), 6.2 GB
        "files": [],
        "language": "en",
    },
    # English small-model sweep (zero-shot, Rwandan English). Multilingual Whisper decoded with the English token:
    "whisper-base-en": {"family": "hf_whisper", "repo": "openai/whisper-base", "files": [], "language": "en"},  # 74M
    "whisper-small-en": {"family": "hf_whisper", "repo": "openai/whisper-small", "files": [], "language": "en"},  # 244M
    # English-only Whisper (".en"): these models take no language or task token
    "whisper-tiny.en": {"family": "hf_whisper", "repo": "openai/whisper-tiny.en", "files": [], "english_only": True},  # 39M
    "whisper-base.en": {"family": "hf_whisper", "repo": "openai/whisper-base.en", "files": [], "english_only": True},  # 74M
    "whisper-small.en": {"family": "hf_whisper", "repo": "openai/whisper-small.en", "files": [], "english_only": True},  # 244M
    "distil-small.en": {"family": "hf_whisper", "repo": "distil-whisper/distil-small.en", "files": [], "english_only": True},  # 166M
    "moonshine-tiny": {"family": "hf_moonshine", "repo": "UsefulSensors/moonshine-tiny", "files": [], "english_only": True},  # 27M
    "moonshine-base": {"family": "hf_moonshine", "repo": "UsefulSensors/moonshine-base", "files": [], "english_only": True},  # 61M
    "wav2vec2-base-960h": {"family": "hf_ctc", "repo": "facebook/wav2vec2-base-960h", "files": []},  # 95M, CTC, LibriSpeech
    "parakeet-ctc-0.6b": {"family": "nemo_ctc", "repo": "nvidia/parakeet-ctc-0.6b", "files": []},  # 600M FastConformer CTC
    "parakeet-tdt-0.6b-v2": {"family": "nemo_rnnt", "repo": "nvidia/parakeet-tdt-0.6b-v2", "files": []},  # 600M FastConformer TDT
    "fastconformer-ctc-en": {"family": "nemo_ctc", "repo": "nvidia/stt_en_fastconformer_ctc_large", "files": []},  # 115M
    # CDLI Whisper fine-tuned on Kenyan and Ugandan non-standard English (CDLI has no Rwandan English small model)
    "whisper-small-cdli-ke-en": {"family": "hf_whisper", "repo": "cdli/whisper-small_finetuned_kenyan_english_nonstandard_speech_v1.0",
                                 "files": [], "language": "en"},
    "whisper-small-cdli-ug-en": {"family": "hf_whisper", "repo": "cdli/whisper-small_finetuned_ugandan_english_nonstandard_speech_v1.0",
                                 "files": [], "language": "en"},
    "whisper-tiny-cdli-ke-en": {"family": "hf_whisper", "repo": "cdli/whisper-tiny_finetuned_kenyan_english_nonstandard_speech_v0.9",
                                "files": [], "language": "en"},
    # English fine-tunes on Rwandan English train (local run folders, git-ignored; made on molab)
    "fastconformer-ctc-en-ft": {"family": "nemo_ctc", "repo": str(config.RUNS_DIR / "fastconformer-ctc-en-ft" / "best.nemo"), "files": []},
    "parakeet-ctc-en-ft": {"family": "nemo_ctc", "repo": str(config.RUNS_DIR / "parakeet-ctc-en-ft" / "best.nemo"), "files": []},
    "whisper-small-ug-en-ft": {"family": "hf_whisper", "repo": str(config.RUNS_DIR / "whisper-small-ug-en-ft" / "best"), "files": [],
                               "language": "en"},  # started from CDLI Whisper small, Ugandan English (src/finetune_whisper.py)
    "whisper-small-en-ft": {"family": "hf_whisper", "repo": str(config.RUNS_DIR / "whisper-small-en-ft" / "best"), "files": [],
                            "language": "en"},  # started from base openai/whisper-small
    # The two English NeMo fine-tunes as ONNX (raw audio in, log probabilities out), made by src/export_nemo_onnx.py --language en; private
    "fastconformer-ctc-en-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/fastconformer-ctc-en-ft-onnx",
                                  "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    # The app's candidates (10-epoch protocol; -noise: trained with noise augmentation), fp32 ONNX and int8 (src/quantize_onnx.py).
    "nemo-ky-10ep-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/nemo-ctc-ky-ft-10ep-onnx", "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    "nemo-ky-10ep-int8": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/nemo-ctc-ky-ft-10ep-onnx", "files": ["model.int8.onnx", "labels.json"]},
    "nemo-ky-10ep-noise-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/nemo-ctc-ky-ft-10ep-noise-onnx", "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    "nemo-ky-10ep-noise-int8": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/nemo-ctc-ky-ft-10ep-noise-onnx", "files": ["model.int8.onnx", "labels.json"]},
    "fastconformer-en-10ep-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/fastconformer-ctc-en-ft-10ep-onnx", "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    "fastconformer-en-10ep-int8": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/fastconformer-ctc-en-ft-10ep-onnx", "files": ["model.int8.onnx", "labels.json"]},
    "fastconformer-en-10ep-noise-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/fastconformer-ctc-en-ft-10ep-noise-onnx", "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    "fastconformer-en-10ep-noise-int8": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/fastconformer-ctc-en-ft-10ep-noise-onnx", "files": ["model.int8.onnx", "labels.json"]},
    "parakeet-ctc-en-onnx": {"family": "onnx_nemo_ctc", "repo": "oluwagbotty/parakeet-ctc-en-ft-onnx",
                             "files": ["model.onnx", "model.onnx.data", "labels.json"]},
    "whisper-small-cdli": {
        "family": "hf_whisper",
        "repo": "cdli/whisper-small_finetuned_rwandan_kinyarwanda_nonstandard_speech_v1.0",  # CDLI small, 0.97 GB
        "files": [],
    },
    "nemo-ctc-onnx": {
        "family": "onnx_nemo_ctc",
        "repo": "oluwagbotty/nemo-ctc-lr1e-4-onnx",  # private; made by src/export_nemo_onnx.py (raw audio in, log probabilities out)
        "files": ["model.onnx", "model.onnx.data", "labels.json"],  # the graph finds model.onnx.data next to it
    },
    "w2vbert-ky-int8": {
        "family": "onnx_w2vbert",
        "repo": "OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx",
        "files": ["model.int8.onnx", "vocab.txt", "config.json"],
    },
}


LOOP_THRESHOLD = 2.4  # Whisper's compression-ratio limit; it caught all 17 baseline loops (CLAUDE.md section 5)


def looks_like_loop(text):
    """Repeated text compresses very well, so a high compression ratio means a likely loop."""
    b = text.encode()
    return bool(b) and len(b) / len(zlib.compress(b)) > LOOP_THRESHOLD


def load_vocab(path):
    """Read 'token id' lines into {id: token}."""
    vocab = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            token, idx = line.rsplit(" ", 1)
            vocab[int(idx)] = token
    return vocab


def ctc_greedy_decode(ids, vocab, blank, word_mark="▁", skip=("[UNK]", "<s>", "</s>", "[PAD]")):
    """Greedy CTC: collapse repeats, drop blanks and special tokens, turn the word mark into a space."""
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            token = vocab[i]
            if token not in skip:
                out.append(token)
        prev = i
    return "".join(out).replace(word_mark, " ").strip()


# Note: `device` is only used by the PyTorch model. The ONNX models always run on the CPU.


class SherpaOmnilingual:
    """Omnilingual ASR CTC 300M, int8, run with sherpa-onnx. No language setting is needed."""

    def __init__(self, paths, num_threads, device):
        import sherpa_onnx

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=paths["model.int8.onnx"], tokens=paths["tokens.txt"], num_threads=num_threads)

    def transcribe(self, arrays):
        texts = []
        for a in arrays:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(SR, np.asarray(a, dtype=np.float32))
            self.recognizer.decode_stream(stream)
            texts.append(stream.result.text.strip())
        return texts


class OnnxW2vBert:
    """w2v-BERT 2.0 Kinyarwanda CTC, int8 ONNX. Input is stacked log-mel features, not raw audio."""

    BLANK = 29  # "<blk>" in vocab.txt

    def __init__(self, paths, num_threads, device):
        import onnxruntime as ort
        from transformers import SeamlessM4TFeatureExtractor

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(paths["model.int8.onnx"], opts, providers=["CPUExecutionProvider"])
        self.vocab = load_vocab(paths["vocab.txt"])
        self.features = SeamlessM4TFeatureExtractor()

    def transcribe(self, arrays):
        texts = []
        for a in arrays:  # one clip at a time, so padding never affects the result
            f = self.features(np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="np")
            feats = f["input_features"].astype(np.float32)
            lens = np.array([feats.shape[1]], dtype=np.int64)
            logprobs = self.session.run(None, {"features": feats, "features_lens": lens})[0]
            texts.append(ctc_greedy_decode(logprobs[0].argmax(-1), self.vocab, self.BLANK))
        return texts


class OnnxNemoCtc:
    """The fine-tuned NeMo CTC model exported to ONNX by src/export_nemo_onnx.py: raw 16 kHz audio in, log probabilities out, so it
    runs with onnxruntime alone (no NeMo). Greedy decoding with the exported label list (sentencepiece tokens, blank last)."""

    def __init__(self, paths, num_threads, device):
        import json

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        model_file = paths["model.int8.onnx"] if "model.int8.onnx" in paths else paths["model.onnx"]  # int8: src/quantize_onnx.py
        self.session = ort.InferenceSession(model_file, opts, providers=["CPUExecutionProvider"])
        self.labels = json.loads(Path(paths["labels.json"]).read_text(encoding="utf-8"))
        self.size = round(sum(Path(paths[f]).stat().st_size for f in paths if f.startswith("model.") and ".onnx" in f) / 1e6)  # graph + weights file, or the int8 file

    def size_mb(self):
        return self.size

    def logprobs(self, audio):
        audio = np.asarray(audio, dtype=np.float32)[None, :]
        return self.session.run(["log_probs"], {"audio": audio, "length": np.array([audio.shape[1]], dtype=np.int64)})[0][0]

    def transcribe(self, arrays):
        import lm_decode

        return [lm_decode.greedy_text(self.logprobs(a), self.labels) for a in arrays]


INT8_FILE = "model_int8.pt"  # the int8 weights (plain tensors) saved by src/export_int8.py, next to config.json


def saved_int8_file(folder):
    """Path of the saved int8 model in `folder`, or None if there is none."""
    path = Path(folder) / INT8_FILE
    return path if path.exists() else None


def use_quantized_engine():
    """Pick the int8 kernels for this CPU: qnnpack on ARM, fbgemm on x86. Must be set before int8 layers are built or loaded."""
    import platform

    import torch

    torch.backends.quantized.engine = "qnnpack" if platform.machine() in {"arm64", "aarch64"} else "fbgemm"


def int8_state_dict(model):
    """The weights of an int8 model as plain tensors only: for every quantised Linear layer the int8 values, the weight
    scale, the weight zero point and the bias, plus all other tensors as they are (the layers' own scale and zero_point
    entries stay under their own names, the layer needs them when it is loaded). Plain tensors keep the file free of code and of
    quantisation objects, so it loads with weights_only=True in any import order."""
    from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear

    import torch

    state = {k: v for k, v in model.state_dict().items() if "_packed_params" not in k}
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            weight, bias = module._weight_bias()
            state[f"{name}.int8_weight"] = weight.int_repr()
            state[f"{name}.weight_scale"] = torch.tensor(weight.q_scale(), dtype=torch.float32)
            state[f"{name}.weight_zero_point"] = torch.tensor(weight.q_zero_point(), dtype=torch.int64)
            if bias is not None:
                state[f"{name}.bias"] = bias.detach()
    return state


def load_int8_model(folder):
    """Build the model from folder/config.json on the meta device (no memory), swap every Linear layer for an int8 layer
    and fill them from the saved int8 weights. The fp32 weights are never built, so peak memory stays near the int8
    size. The file is read with weights_only=True, so no code is read from it."""
    import torch
    from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear
    from transformers import AutoConfig, AutoModelForCTC

    use_quantized_engine()
    with torch.device("meta"):
        model = AutoModelForCTC.from_config(AutoConfig.from_pretrained(folder)).eval()
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, QuantizedLinear(child.in_features, child.out_features,
                                                      bias_=child.bias is not None, dtype=torch.qint8))
    state = torch.load(saved_int8_file(folder), map_location="cpu", weights_only=True)
    for name, module in model.named_modules():
        if isinstance(module, QuantizedLinear):
            scale, zero_point = float(state.pop(f"{name}.weight_scale")), int(state.pop(f"{name}.weight_zero_point"))
            # (int8 - zero point) * scale gives back exactly the quantised weight when it is quantised again
            weight = torch.quantize_per_tensor((state.pop(f"{name}.int8_weight").float() - zero_point) * scale,
                                               scale, zero_point, torch.qint8)
            module.set_weight_bias(weight, state.pop(f"{name}.bias") if f"{name}.bias" in state else None)
            module.scale, module.zero_point = float(state.pop(f"{name}.scale")), int(state.pop(f"{name}.zero_point"))
    for key, tensor in state.items():  # everything left is a plain parameter or buffer: assign it by name
        owner, _, attr = key.rpartition(".")
        module = model.get_submodule(owner)
        if attr in module._parameters:
            module._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            assert attr in module._buffers, f"unexpected tensor in the int8 file: {key}"
            module._buffers[attr] = tensor
    on_meta = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.device.type == "meta"]
    assert not on_meta, f"tensors without weights after loading: {on_meta[:5]}"
    return model.eval()


def quantize_linear_int8(model):
    """Dynamic int8 quantisation of the Linear layers (weights int8, activations quantised on the fly)."""
    import torch
    from torch.ao.quantization import quantize_dynamic

    use_quantized_engine()
    return quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def weights_size_mb(model):
    """Size of the weights in MB, counting int8 for quantised Linear layers. Counts bytes directly, no pickling."""
    from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear

    total = 0
    for m in model.modules():
        if isinstance(m, QuantizedLinear):
            weight, bias = m._weight_bias()
            total += weight.numel() * weight.element_size()
            total += bias.numel() * bias.element_size() if bias is not None else 0
        else:
            for t in [*m.parameters(recurse=False), *m.buffers(recurse=False)]:
                total += t.numel() * t.element_size()
    return total / 1e6


class HfW2vBert:
    """w2v-BERT 2.0 Kinyarwanda CTC in PyTorch (fp32), the reference we also fine-tune from."""

    def __init__(self, paths, num_threads, device):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        import config

        self.torch = torch
        quantize = "quantize" in paths and paths["quantize"]
        saved = saved_int8_file(paths["repo"])
        self.device = "cpu" if (quantize or saved) else (device or config.get_device())  # int8 kernels are CPU only
        torch.set_num_threads(num_threads)
        self.processor = AutoProcessor.from_pretrained(paths["repo"])
        if saved:  # a saved int8 model loads directly, the fp32 model is never built (lower peak memory)
            model = load_int8_model(paths["repo"])
        else:
            model = AutoModelForCTC.from_pretrained(paths["repo"]).eval()
            if quantize:
                model = quantize_linear_int8(model)
        self.model = model.to(self.device)

    def size_mb(self):
        """Weight size in MB. Peak memory cannot show the int8 saving, because the fp32 model is loaded first."""
        return weights_size_mb(self.model)

    def transcribe(self, arrays):
        texts = []
        for a in arrays:  # one clip at a time, so padding never affects the result
            f = self.processor(np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="pt")
            with self.torch.inference_mode():
                logits = self.model(**f.to(self.device)).logits
            texts.append(self.processor.batch_decode(logits.argmax(-1).cpu().numpy())[0].strip())
        return texts


class HfWhisper:
    """A Whisper model run with transformers. fp16 on cuda (fp32 if paths has "fp32"), fp32 on mps and cpu. Greedy decoding."""

    LANGUAGE = "sw"  # CDLI decodes Kinyarwanda with the Swahili language token. A registry "language" entry replaces it
    MAX_NEW_TOKENS = 444  # Whisper's limit of 448 minus the 4 prompt tokens. CDLI's pooled WER includes loops this long

    def __init__(self, paths, num_threads, device):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        import config

        self.torch = torch
        self.device = device or config.get_device()
        dtype = torch.float16 if self.device == "cuda" and "fp32" not in paths else torch.float32
        torch.set_num_threads(num_threads)
        self.processor = AutoProcessor.from_pretrained(paths["repo"])
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            paths["repo"], dtype=dtype, low_cpu_mem_usage=True).to(self.device).eval()
        gc = self.model.generation_config
        english_only = "english_only" in paths  # ".en" and Moonshine models refuse a language or task token
        self.language = "en" if english_only else paths["language"] if "language" in paths else self.LANGUAGE
        gc.num_beams, gc.do_sample = 1, False
        if not english_only:
            gc.language, gc.task = self.language, "transcribe"
        self.dtype = dtype
        self.last_raw, self.last_fixed = [], []  # plain greedy text, and whether the loop fix was used

    def features(self, a):
        return self.processor.feature_extractor(np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="pt").input_features

    def token_limit(self, a):
        return self.MAX_NEW_TOKENS

    def _generate(self, feats, limit, **kwargs):
        with self.torch.inference_mode():
            ids = self.model.generate(feats.to(self.device, self.dtype), max_new_tokens=limit, **kwargs)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def transcribe(self, arrays):
        """Return the final texts. A clip that looks like a loop is decoded again with repeated
        4-word sequences blocked. The plain text is kept in last_raw."""
        texts, self.last_raw, self.last_fixed = [], [], []
        for a in arrays:  # one clip at a time
            feats, limit = self.features(a), self.token_limit(a)
            raw = self._generate(feats, limit)
            fixed = looks_like_loop(raw)
            texts.append(self._generate(feats, limit, no_repeat_ngram_size=4) if fixed else raw)
            self.last_raw.append(raw)
            self.last_fixed.append(fixed)
        return texts


class HfMoonshine(HfWhisper):
    """Moonshine (Useful Sensors), a small English-only encoder-decoder made for devices. Same greedy decoding and loop fix as
    Whisper, but it reads raw audio (no 30 s padding) and its token limit grows with clip length, as on the model card."""

    TOKENS_PER_SECOND = 6.5  # model card: max_length = audio seconds x 6.5

    def features(self, a):
        return self.processor(np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="pt").input_values

    def token_limit(self, a):
        return max(1, int(len(a) / SR * self.TOKENS_PER_SECOND))


def texts_from_nemo_output(out):
    """The transcripts from what NeMo's transcribe() returned: a list of strings, a list of hypotheses (with .text),
    or a tuple whose first item is one of those (the return type differs between NeMo versions)."""
    if isinstance(out, tuple):
        out = out[0]
    return [str(getattr(item, "text", item)).strip() for item in out]


class NemoCtc:
    """A NeMo Conformer-CTC model with BPE tokens. `repo` is a Hugging Face name or a local .nemo file.
    Needs the nemo_toolkit package (Linux; scripts/molab/setup_env.py installs it). Runs on the GPU if there is one."""

    MODEL_CLASS = "EncDecCTCModelBPE"  # the NeMo class that holds the model (NemoRnnt changes it)

    def __init__(self, paths, num_threads, device):
        import nemo.collections.asr as nemo_asr
        import torch
        from nemo.utils import logging as nemo_logging

        nemo_logging.setLevel(nemo_logging.ERROR)  # NeMo prints several warning lines for every transcribe() call
        self.device = "cuda" if torch.cuda.is_available() and device in (None, "cuda") else "cpu"  # NeMo has no MPS support
        torch.set_num_threads(num_threads)
        repo, cls = paths["repo"], getattr(nemo_asr.models, self.MODEL_CLASS)
        model = cls.restore_from(repo, map_location="cpu") if repo.endswith(".nemo") else cls.from_pretrained(repo, map_location="cpu")
        self.model = model.to(self.device).eval()

    def size_mb(self):
        return round(sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6)

    def transcribe(self, arrays):
        import tempfile

        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for i, a in enumerate(arrays):
                path = Path(tmp) / f"{i}.wav"
                sf.write(path, np.asarray(a, dtype=np.float32), SR)
                files.append(str(path))
            try:  # the first argument is a list of wav files in every NeMo version
                out = self.model.transcribe(files, batch_size=len(files), verbose=False)  # no progress bar
            except TypeError:  # older NeMo versions have no verbose argument
                out = self.model.transcribe(files, batch_size=len(files))
        return texts_from_nemo_output(out)


class NemoRnnt(NemoCtc):
    """A NeMo Conformer-Transducer (RNN-T) model with BPE tokens. Everything else is as for NemoCtc.
    Unlike CTC, decoding is a loop over the frames, so it can be slower on the CPU."""

    MODEL_CLASS = "EncDecRNNTBPEModel"


FAMILIES = {"sherpa_omnilingual": SherpaOmnilingual, "onnx_w2vbert": OnnxW2vBert, "onnx_nemo_ctc": OnnxNemoCtc, "hf_w2vbert": HfW2vBert,
            "hf_whisper": HfWhisper, "hf_moonshine": HfMoonshine, "nemo_ctc": NemoCtc, "nemo_rnnt": NemoRnnt,
            "hf_ctc": HfW2vBert}  # hf_ctc: any transformers CTC model (wav2vec2); the w2v-BERT loader is not w2v-BERT specific


def download(name):
    """Download only the files we need. Return {file name: local path}."""
    spec = MODELS[name]
    return {f: hf_hub_download(spec["repo"], f) for f in spec["files"]}


def load_model(name, num_threads=4, device=None, fp32=False, repo=None):
    """fp32=True makes a Whisper model run in fp32 on cuda too (other families ignore it). repo replaces the registry
    entry's repo or local path, for example to score the weights of a variant run."""
    spec = MODELS[name]
    paths = {"repo": repo or spec["repo"], **download(name)}
    if "quantize" in spec:
        paths["quantize"] = spec["quantize"]
    if "language" in spec:
        paths["language"] = spec["language"]
    if "english_only" in spec:
        paths["english_only"] = spec["english_only"]
    if fp32:
        paths["fp32"] = True
    return FAMILIES[spec["family"]](paths, num_threads, device)
