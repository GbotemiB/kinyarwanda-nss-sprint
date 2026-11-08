# English results

Rwandan English test split (1,115 clips, 9 speakers), plain normaliser (as on CDLI's English card), loops fixed, unless marked.

## Baselines

| Model | Pooled WER | Per-utterance WER | CER | Loops |
|---|---|---|---|---|
| CDLI Whisper large, English | 23.5 (card 24) | 24.8 (card 25) | 15.7 | 0 |
| Base Whisper large-v3 | 37.7 (raw 73.1, card 75) | 41.6 (card 42) | 25.0 | 31 |

English is much easier than Kinyarwanda for the same recipe (23.5 against 72.8 raw pooled). Read sentences are harder than picture
descriptions in English (25.1 against 23.1 for CDLI large). CDLI has no Rwandan English small model.

## Zero-shot sweep of 16 small models

| Model | Size | Pooled WER | CER | Loops |
|---|---|---|---|---|
| CDLI Whisper small, Ugandan English | 244 M | 37.7 | 23.8 | 7 |
| CDLI Whisper small, Kenyan English | 244 M | 41.8 | 27.1 | 70 |
| Parakeet-TDT 0.6B v2 | 0.6 B | 41.9 | 28.3 | 0 |
| Parakeet-CTC 0.6B | 0.6 B | 45.3 | 26.9 | 0 |
| NeMo FastConformer-CTC large | 115 M | 50.3 | 30.9 | 0 |
| Whisper small (multilingual) | 244 M | 52.1 | 32.2 | 92 |
| Whisper tiny/base, Moonshine, CDLI Kenyan tiny | | 69.5 to 81.3 | | many |

The NeMo models never loop; small Whisper models loop a lot.

## Fine-tunes

Same protocol as Kinyarwanda (train only, dev for checkpoint, test once). NeMo runs use bf16 (`--precision bf16-mixed`; fp16 gave nan for
Parakeet).

| Run | Pooled WER | CER | Per-utterance WER | Loops |
|---|---|---|---|---|
| Whisper small from CDLI Ugandan (`whisper-small-ug-en-ft`) | 24.7 | 16.3 | 25.7 | 1 |
| Whisper small from base `openai/whisper-small` | 26.0 | 17.5 | 27.4 | 0 |
| Parakeet-CTC 0.6B | 27.0 | 17.5 | 29.9 | 0 |
| FastConformer-CTC 115M | 28.3 | 18.1 | 31.3 | 0 |
| FastConformer, 10-epoch, noise-trained (app model) | 26.5 | 17.1 | 29.8 | 0 |

- Ugandan-start Whisper small against CDLI large: +1.2 (+0.1 to +2.0), close at one sixth of the size.
- Seed repeats (10-epoch): Whisper small Ugandan 24.7 / 24.5 / 25.3; Parakeet-CTC 26.2 / 25.4 / 26.1.
- A longer Whisper run (10 epochs) gave no gain: the in-training dev WER kept falling only because loops faded.

## Word language models

Corpora: `cv` (Common Voice English, CC0, mostly Wikipedia) and `mix` (cv + English train transcripts x20).

| Model | Greedy | + cv | + mix |
|---|---|---|---|
| FastConformer | 28.3 | 26.8 | 25.6 |
| Parakeet-CTC | 27.0 | 25.1 | **24.2** |

- The cv model added nothing: dev chose alpha 0, so the cv rows are plain beam search.
- Parakeet + mix minus CDLI large: +0.7 (-0.4 to +1.9), tied.
- Most of the mix gain is on read sentences; on picture descriptions it is about 1.5 points, and it fixes word choice and spacing, not spelling.
