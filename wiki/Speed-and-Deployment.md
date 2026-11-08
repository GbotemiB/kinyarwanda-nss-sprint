# Speed and deployment

The project's hard constraint is low cost: small models, CPU inference, offline use.

## CPU speed and memory (`src/cpu_benchmark.py`)

Apple M1 Pro, the same 10 sample clips per language (about 15 s each), each thread count in a fresh process. The 2-thread rows stand in
for a budget laptop and are probably optimistic. RTF (real-time factor) is decode time / audio time; below 1 is faster than real time.

| Model | Weights | s per clip, 10 / 2 threads | RTF, 2 threads | Peak RAM | Test WER |
|---|---|---|---|---|---|
| NeMo CTC ONNX (Kinyarwanda) | 0.51 GB | 0.43 / 0.81 | 0.061 | 1.6 GB | 39.7 greedy, 36.3 with LM |
| FastConformer ONNX (English) | 0.49 GB | 0.35 / 0.36 | 0.023 | 1.1 GB | 28.3 (26.5 noise-trained) |
| Parakeet-CTC ONNX (English) | 2.48 GB | 0.85 / 1.64 | 0.102 | 3.1 GB | 27.0, 24.2 with LM |
| Whisper small (CDLI, Kinyarwanda) | 0.97 GB | 1.6 / 2.9 | 0.19 | 1.8 GB | 47.6 |
| Whisper small, Ugandan-start fine-tune (English) | 0.97 GB | 1.46 / 2.83 | 0.22 | 1.8 GB | 24.7 |
| w2v-BERT int8, saved file | 0.8 GB | 5.0 / 8.9 | 0.69 | 2.2 to 3.0 GB | 38.7, 34.8 with LM |
| w2v-BERT fp32 | 2.3 GB | 6.7 / 8.9 | 0.65 | 3.4 GB | 38.7 |
| Omnilingual 300M int8 (zero-shot) | 0.37 GB | 2.2 / 2.2 | 0.17 | 1.2 GB | not comparable |
| CDLI Whisper large, Kinyarwanda | 6.2 GB | 8.9 / 17.6 (slowest clip 27.1) | **1.23** | 7.2 GB | 39.9 |
| CDLI Whisper large, English | 6.2 GB | 8.4 / 17.1 (slowest clip 25.1) | **1.20** | 7.1 GB | 23.5 |

- CDLI Whisper large is slower than real time on 2 threads; a loop would add up to 444 decoding steps more.
- At 2 threads NeMo ONNX is about 22 times faster than CDLI large for the same accuracy, with about a quarter of the memory.
- CTC time grows with clip length; Whisper pads every clip to 30 s.
- The KenLM beam search adds no measurable time (molab: NeMo 0.86 s greedy against 0.74 to 0.68 s with the LM at 2 threads, within noise).
- Not yet unified: a few rows were measured on molab's server CPU (Intel Xeon, Emerald Rapids). Phone speed is not measured yet.

## ONNX export (`src/export_nemo_onnx.py`)

One ONNX graph from raw 16 kHz audio to log probabilities (NeMo front end + encoder + decoder), so a device needs only onnxruntime.

- The legacy torch exporter fails on the complex STFT; the newer exporter (dynamo) at opset 18 works (opset 17 fails on Pad).
- Files: `model.onnx` (graph), `model.onnx.data` (weights), `labels.json`.
- Check: greedy text identical to NeMo on 50 of 50 test clips for every exported model (largest log-probability difference 0.0015 to 0.0044).
- NeMo 3.0 gotcha: `normalize_batch` calls `.item()` when a GPU is visible, which `torch.export` cannot trace; the script hides the GPU.

## int8 (`src/quantize_onnx.py`)

Dynamic int8 of the matrix multiplications only. Convolutions stay fp32, because onnxruntime has no CPU kernel for int8 convolutions
(`ConvInteger`) on every platform. The result is one file, `model.int8.onnx`, in the same Hub repo.

200 stratified test clips, Mac CPU, 8 threads:

| Model | fp32 WER / CER | int8 WER / CER | int8 minus fp32 WER (interval) | Size | Median s per clip |
|---|---|---|---|---|---|
| NeMo Kinyarwanda, clean-trained | 37.0 / 11.6 | 37.2 / 11.6 | +0.2 (-0.7 to +1.1) | 509 → 196 MB | |
| NeMo Kinyarwanda, noise-trained | 37.2 / 11.5 | 37.3 / 11.6 | +0.0 (-1.2 to +1.2) | 509 → 196 MB | 0.59 → 0.42 |
| FastConformer English, clean-trained | 27.0 / 17.3 | 27.4 / 17.8 | +0.4 (-0.4 to +1.2) | 486 → 184 MB | |
| FastConformer English, noise-trained | 26.5 / 17.1 | 27.0 / 17.5 | +0.5 (-0.6 to +1.5) | 486 → 184 MB | 0.21 → 0.14 |

int8 costs at most about half a point, inside every interval, at 38% of the size and about 30% less time.

## Registry names (`src/models.py`)

| Name | Model |
|---|---|
| `nemo-ky-10ep-noise-int8` | App model, Kinyarwanda |
| `fastconformer-en-10ep-noise-int8` | App model, English |
| `nemo-ky-10ep[-noise]-onnx`, `fastconformer-en-10ep[-noise]-onnx` | fp32 ONNX versions |
| `nemo-ctc-onnx`, `fastconformer-ctc-en-onnx`, `parakeet-ctc-en-onnx` | Earlier ONNX exports |
| `w2vbert-ky-ft-3ep`, `w2vbert-ky-ft-3ep-int8` | Best w2v-BERT, PyTorch |
| `whisper-ky-cdli`, `whisper-en-cdli`, `whisper-small-cdli` | CDLI baselines |
