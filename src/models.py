# Registry of the small ASR models we test, with one loader and one transcribe() per model.
# Every model object has: transcribe(list of 16 kHz mono float32 arrays) -> list of str.
# Heavy imports (onnxruntime, sherpa_onnx) happen inside the loaders, so this file imports fast.
import zlib
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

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
    },
    "whisper-ky-cdli": {
        "family": "hf_whisper",
        "repo": "cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0",  # CDLI baseline, 6.2 GB
        "files": [],
    },
    "whisper-small-cdli": {
        "family": "hf_whisper",
        "repo": "cdli/whisper-small_finetuned_rwandan_kinyarwanda_nonstandard_speech_v1.0",  # CDLI small, 0.97 GB
        "files": [],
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


def quantize_linear_int8(model):
    """Dynamic int8 quantisation of the Linear layers (weights int8, activations quantised on the fly)."""
    import platform

    import torch
    from torch.ao.quantization import quantize_dynamic

    torch.backends.quantized.engine = "qnnpack" if platform.machine() in {"arm64", "aarch64"} else "fbgemm"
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
        self.device = "cpu" if quantize else (device or config.get_device())  # int8 kernels are CPU only
        torch.set_num_threads(num_threads)
        self.processor = AutoProcessor.from_pretrained(paths["repo"])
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

    LANGUAGE = "sw"  # CDLI decodes Kinyarwanda with the Swahili language token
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
        gc.language, gc.task, gc.num_beams, gc.do_sample = self.LANGUAGE, "transcribe", 1, False
        self.dtype = dtype
        self.last_raw, self.last_fixed = [], []  # plain greedy text, and whether the loop fix was used

    def _generate(self, feats, **kwargs):
        with self.torch.inference_mode():
            ids = self.model.generate(feats.to(self.device, self.dtype), max_new_tokens=self.MAX_NEW_TOKENS, **kwargs)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def transcribe(self, arrays):
        """Return the final texts. A clip that looks like a loop is decoded again with repeated
        4-word sequences blocked (as in baseline_ky_nss.py). The plain text is kept in last_raw."""
        texts, self.last_raw, self.last_fixed = [], [], []
        for a in arrays:  # one clip at a time
            feats = self.processor.feature_extractor(
                np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="pt").input_features
            raw = self._generate(feats)
            fixed = looks_like_loop(raw)
            texts.append(self._generate(feats, no_repeat_ngram_size=4) if fixed else raw)
            self.last_raw.append(raw)
            self.last_fixed.append(fixed)
        return texts


FAMILIES = {"sherpa_omnilingual": SherpaOmnilingual, "onnx_w2vbert": OnnxW2vBert, "hf_w2vbert": HfW2vBert,
            "hf_whisper": HfWhisper}


def download(name):
    """Download only the files we need. Return {file name: local path}."""
    spec = MODELS[name]
    return {f: hf_hub_download(spec["repo"], f) for f in spec["files"]}


def load_model(name, num_threads=4, device=None, fp32=False):
    """fp32=True makes a Whisper model run in fp32 on cuda too (other families ignore it)."""
    spec = MODELS[name]
    paths = {"repo": spec["repo"], **download(name)}
    if "quantize" in spec:
        paths["quantize"] = spec["quantize"]
    if fp32:
        paths["fp32"] = True
    return FAMILIES[spec["family"]](paths, num_threads, device)
