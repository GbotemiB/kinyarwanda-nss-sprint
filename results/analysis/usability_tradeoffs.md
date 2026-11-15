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
