# Registry of the small ASR models we test, with one loader and one transcribe() per model.
# Every model object has: transcribe(list of 16 kHz mono float32 arrays) -> list of str.
# Heavy imports (onnxruntime, sherpa_onnx) happen inside the loaders, so this file imports fast.
import numpy as np
from huggingface_hub import hf_hub_download

SR = 16000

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
    "w2vbert-ky-int8": {
        "family": "onnx_w2vbert",
        "repo": "OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx",
        "files": ["model.int8.onnx", "vocab.txt", "config.json"],
    },
}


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


class HfW2vBert:
    """w2v-BERT 2.0 Kinyarwanda CTC in PyTorch (fp32), the reference we also fine-tune from."""

    def __init__(self, paths, num_threads, device):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        import config

        self.torch = torch
        self.device = device or config.get_device()
        torch.set_num_threads(num_threads)
        self.processor = AutoProcessor.from_pretrained(paths["repo"])
        self.model = AutoModelForCTC.from_pretrained(paths["repo"]).to(self.device).eval()

    def transcribe(self, arrays):
        texts = []
        for a in arrays:  # one clip at a time, so padding never affects the result
            f = self.processor(np.asarray(a, dtype=np.float32), sampling_rate=SR, return_tensors="pt")
            with self.torch.inference_mode():
                logits = self.model(**f.to(self.device)).logits
            texts.append(self.processor.batch_decode(logits.argmax(-1).cpu().numpy())[0].strip())
        return texts


FAMILIES = {"sherpa_omnilingual": SherpaOmnilingual, "onnx_w2vbert": OnnxW2vBert, "hf_w2vbert": HfW2vBert}


def download(name):
    """Download only the files we need. Return {file name: local path}."""
    spec = MODELS[name]
    return {f: hf_hub_download(spec["repo"], f) for f in spec["files"]}


def load_model(name, num_threads=4, device=None):
    spec = MODELS[name]
    paths = {"repo": spec["repo"], **download(name)}
    return FAMILIES[spec["family"]](paths, num_threads, device)
