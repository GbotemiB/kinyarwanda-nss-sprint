# Speed and deployment

The project's hard constraint is low cost: small models, CPU inference, offline use.

## CPU speed, memory and the usability trade-off (`scripts/cpu_benchmark_all.sh`, `src/usability_table.py`)

One machine and one method for every row (15 November 2026): Apple M1 Pro, the same 10 sample clips per language (about 15 s each),
10, 4 and 2 threads, each in a fresh process after an untimed warm-up run. Background CPU load was measured before every row (5 to 28%,
recorded in `results/cpu_benchmark_mac.csv`); the 2-thread times match earlier quiet measurements, so the load did not distort them.
Accuracy is the full test set of the model each export comes from (int8 differs by at most about half a WER point, see below);
Kinyarwanda WER and CER are CDLI-style, English plain. Phrase top-1: right read sentence first, 340 text-prompt test clips (Kinyarwanda only).
RTF (real-time factor) is decode time / audio time; below 1 is faster than real time. Table: `results/analysis/usability_tradeoffs.csv`.

| Language | Model | Size (MB) | WER / CER | Phrase top-1 | s per clip, 2 / 4 / 10 threads | RTF, 2 threads | Slowest clip, 2 threads (s) | Peak RAM (GB) |
|---|---|---|---|---|---|---|---|---|
| ky | Conformer-CTC, noise-trained, int8 (app) | 196 | 38.5 / 12.6 | 96.2 | 0.56 / 0.31 / 0.27 | 0.041 | 1.1 | 1.4 |
| ky | Conformer-CTC, noise-trained, fp32 ONNX | 509 | 38.5 / 12.6 | 96.2 | 0.82 / 0.46 / 0.40 | 0.060 | 1.6 | 1.6 |
| ky | Conformer-CTC, clean-trained, int8 | 196 | 38.6 / 12.6 | 96.2 | 0.53 / 0.32 / 0.33 | 0.039 | 1.1 | 1.3 |
| ky | Conformer-CTC, clean-trained, fp32 ONNX | 509 | 38.6 / 12.6 | 96.2 | 0.83 / 0.46 / 0.37 | 0.060 | 1.6 | 1.6 |
| ky | w2v-BERT 2.0 fine-tuned, int8 (PyTorch) | 812 | 38.7 / 11.7 | 96.8 | 7.10 / 4.79 / 4.73 | 0.537 | 14.6 | 3.1 |
| ky | CDLI Whisper small (loops fixed) | 967 | 47.6 / 17.5 |  | 2.73 / 1.58 / 1.33 | 0.180 | 2.9 | 2.0 |
| ky | CDLI Whisper large, baseline (loops fixed) | 6170 | 39.9 / 13.7 |  | 16.67 / 9.30 / 7.73 | 1.099 | 17.4 | 8.0 |
| en | FastConformer-CTC, noise-trained, int8 (app) | 184 | 26.5 / 17.2 |  | 0.19 / 0.12 / 0.15 | 0.012 | 0.3 | 0.8 |
| en | FastConformer-CTC, noise-trained, fp32 ONNX | 486 | 26.5 / 17.2 |  | 0.35 / 0.20 / 0.22 | 0.022 | 0.5 | 1.1 |
| en | FastConformer-CTC, clean-trained, int8 | 184 | 26.6 / 17.0 |  | 0.19 / 0.12 / 0.14 | 0.012 | 0.3 | 0.8 |
| en | FastConformer-CTC, clean-trained, fp32 ONNX | 486 | 26.6 / 17.0 |  | 0.35 / 0.20 / 0.19 | 0.022 | 0.5 | 1.1 |
| en | Parakeet-CTC 0.6B fine-tuned, fp32 ONNX | 2480 | 27.0 / 17.5 |  | 1.53 / 0.80 / 0.58 | 0.096 | 2.3 | 3.1 |
| en | Whisper small, Ugandan-start fine-tune | 967 | 24.7 / 16.3 |  | 2.67 / 1.58 / 1.24 | 0.172 | 2.7 | 2.0 |
| en | CDLI Whisper large, baseline | 6170 | 23.5 / 15.7 |  | 16.14 / 8.97 / 6.86 | 1.040 | 16.4 | 8.1 |
- **The app models are the cheapest by far.** At 2 threads the Kinyarwanda int8 model is about 30 times faster than CDLI Whisper large
  (0.56 against 16.67 s per clip), at 3% of its size (196 MB against 6.2 GB) and 1.4 GB against 8 GB of memory, for the same accuracy
  (38.5 against 39.9 WER, inside the 3-point noise floor). English: 0.19 against 16.14 s, for 3 more WER points.
- **CDLI Whisper large is slower than real time on 2 threads** (RTF 1.10 and 1.04), and a repetition loop would add more.
- **An optimised Whisper runtime narrows the gap but does not close it.** CDLI Whisper large converted to CTranslate2 int8
  (faster-whisper, `scripts/ct2_whisper_benchmark.py`, measured separately on 9 November 2026, same Mac and clips) takes 6.0 s per clip
  at 2 threads with a 1.5 GB file and 2.7 GB peak RAM, so the 8-bit Conformer is still about 11 times faster. Only its speed was
  measured, not the accuracy of the int8 conversion. The CDLI repo has no `tokenizer.json`; the unchanged one from
  `openai/whisper-large-v3` was used.
- int8 is 1.5 to 1.8 times faster than fp32 ONNX at 2 threads with the same accuracy.
- w2v-BERT matches the app model on accuracy (and is 1.5 points better with a language model) but is 13 times slower at 2 threads.
- CTC time grows with clip length; Whisper pads every clip to 30 s, so its time hardly depends on the clip.
- The KenLM beam search adds no measurable time (molab: NeMo 0.86 s greedy against 0.74 to 0.68 s with the LM at 2 threads, within noise).
- In the phone browser the Kinyarwanda app model runs at RTF 0.13 (Android, Chrome, 4 threads; [Web app](Web-App.md)).

### Which model for which use and device

| Use | Phone (web app) | Budget laptop (2 threads) | Faster laptop (10 threads) |
|---|---|---|---|
| Phrase mode, Kinyarwanda | App int8 model: 96% top-1, RTF 0.13 | App int8 model: 0.56 s per clip | App int8 model (w2v-BERT is no better in phrase mode: 96.8% top-1, 13 to 17 times slower) |
| Free speech, Kinyarwanda | App int8 model: 38.5 WER | App int8 model; w2v-BERT + language model is 3.7 points better (34.8) but takes 7.1 s per clip | w2v-BERT + language model for the best text (4.7 s per clip), or the app model for speed |
| Free speech, English | App int8 model: 26.5 WER | App int8 model: 0.19 s per clip; Whisper small fine-tune is 1.8 points better at 14 times the time and can loop | Parakeet + language model (24.2, 0.6 s per clip) or Whisper small fine-tune (24.7, 1.2 s per clip) |
| Never | Whisper large (6.2 GB, 8 GB RAM) | Whisper large: slower than real time | Whisper large: no accuracy gain over the small models in Kinyarwanda |

The 2-thread Mac rows are a stand-in for a budget laptop and are probably optimistic; a real low-cost laptop or an x86 machine
(Windows laptop through WSL2) has not been measured. Earlier single-model CPU numbers (5 to 9 November, partly on molab) are in
CLAUDE.md section 15; this table replaces them for comparisons.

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
