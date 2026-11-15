# Kinyarwanda results

Test split (1,169 clips, 9 speakers), CDLI-style normaliser, loops fixed, unless marked. Intervals are speaker-bootstrap 95% intervals.

## 1. Baseline and zero-shot models

| Model | Size | Pooled WER | Per-utterance WER | CER | Loops |
|---|---|---|---|---|---|
| CDLI Whisper large (`whisper-ky-cdli`) | 1.55 B | 39.9 (raw 72.8) | 38.4 | 13.7 | 17 fixed |
| CDLI Whisper small (`whisper-small-cdli`) | 0.24 B | 47.6 (raw 83.1) | 45.2 | 17.5 | 17 fixed |
| w2v-BERT 2.0 Kinyarwanda, zero-shot (`w2vbert-ky`) | 0.6 B | 46.4 | 51.2 | 14.6 | 0 |
| Whisper large typical Kinyarwanda (`whisper-ky-leophill`, 500 h) | 1.55 B | 43.6 (raw 69.6) | 46.5 | 15.3 | 29 |
| NeMo Conformer-CTC, zero-shot (50 clips only) | 0.12 B | 59.6 | | 23.1 | 0 |
| Omnilingual 300M int8 (50 text clips only, not comparable) | 0.3 B | 79.6 (plain) | | | 0 |

- Loops: 17 of 1,169 clips (1.5%) produce 15% of all words the CDLI large model predicts; one speaker had 10 of them.
- A strong typical-speech Whisper (leophill) is clearly worse than CDLI large fine-tuned on stuttered speech (+8.1 per-utterance,
  +2.6 to +14.3): fine-tuning on stuttered speech matters more than more typical Kinyarwanda.

## 2. Fine-tuning

Train split only, dev for checkpoint choice, test scored once.

| Run | Pooled WER | Per-utterance WER | CER |
|---|---|---|---|
| w2v-BERT, 1 epoch (Colab; Kaggle run agrees within 0.5) | 39.8 | 42.2 | 12.0 |
| w2v-BERT, best checkpoint of a 5-epoch run (`w2vbert-ky-ft-3ep`) | 38.7 | 40.7 | 11.7 |
| NeMo Conformer-CTC, lr 1e-4, 6 epochs (`nemo-ctc-lr1e-4`) | 39.7 | 41.0 | 13.0 |
| NeMo Conformer-CTC, lr 5e-5 (Kaggle) | 40.7 | 42.6 | 13.4 |
| NeMo Conformer-Transducer (RNN-T) | 42.5 | 42.6 | 22.7 |

- Fine-tuning against zero-shot (w2v-BERT): -7.7 points (-15.1 to -3.5).
- NeMo CTC (120M) ties w2v-BERT (+1.0, -0.8 to +3.3) and CDLI large (-0.2, -3.7 to +4.7), and beats CDLI small (-7.9, -11.9 to -2.5).
- RNN-T is dropped: it deletes words (word deletions 20.1% against 9.0% for CTC, 11 empty outputs), probably emitting blanks through the
  long pauses and blocks of stuttered speech.
- NeMo fine-tuning needs frozen batch-norm statistics (`--freeze_bn`, the default): with small batches dev WER went from 0.76 to 1.50 in
  16 steps without it.

### 10-epoch protocol and seed repeats

One protocol for all later runs (`experiments/finetune.yaml`): up to 10 epochs, early stopping on dev WER (patience 3), best dev checkpoint.

| Model | Seed 1 | Seed 2 | Seed 3 | Spread |
|---|---|---|---|---|
| w2v-BERT (pooled / CER / per-utterance) | 39.4 / 12.3 / 41.2 | 38.8 / 11.9 / 40.7 | 38.0 / 11.6 / 39.0 | 1.4 |
| NeMo CTC (pooled) | 38.6 | 38.3 | 38.7 | 0.4 |
| NeMo CTC, noise-trained | 38.5 | | | |

Training randomness moves pooled WER by 0.4 to 1.4 points; single-run gaps of about 1 point are not real.

## 3. Word language models (KenLM)

5-gram KenLM models decoded with pyctcdecode (beam 100). Alpha (language model weight) and beta (word bonus) are chosen on the 238 dev
picture-prompt clips only; test is decoded once. Corpora (`src/lm_corpus.py`):

- `cv`: Kinyarwanda Common Voice sentences (CC0, 8.5 million words).
- `mix`: `cv` plus the train transcripts repeated 20 times. Private: it holds train-transcript n-grams.
- `big`: `mix` plus Kinyarwanda Wikipedia, KINNEWS and Digital Umuganda text. Private.

| Model | Greedy | + cv | + mix | + big |
|---|---|---|---|---|
| NeMo CTC (`nemo-ctc-lr1e-4`) | 39.7 | 37.7 | 36.3 (fine grid) | |
| NeMo CTC, 10-epoch | 38.6 | 36.9 | 36.4 | 36.3 |
| w2v-BERT (`w2vbert-ky-ft-3ep`) | 38.7 | 35.5 | **34.8** | |
| w2v-BERT, 10-epoch | 39.4 | 36.8 | 35.3 | 35.2 |

- w2v-BERT + mix is the best single system: 34.8 pooled (30.2 to 39.8), 35.3 per-utterance, CER 11.5; better than greedy on all 9
  speakers (-3.9, -6.4 to -1.9) and than CDLI large (-5.1, -8.1 to -1.7).
- The language model adds no measurable CPU time (about +0.3 GB RAM).
- The bigger text did not help: out-of-vocabulary test words fell only from 4.5% to 3.9%; big minus mix -0.1 (-0.5 to +0.4) for NeMo,
  -0.2 (-0.4 to +0.1) for w2v-BERT.
- Most of the gain is on text prompts, whose sentences are in the train transcripts (phrase-mode-like). Judge open speech on picture prompts:
  NeMo 43.6 to 40.3 with mix.

## 4. Phrase mode

Closest phrase by edit distance, after removing stutter repetitions, against the bank of train read sentences (`src/phrase_match.py`).
340 text-prompt test clips:

| Model | Top-1 | Top-5 | WER before / after snapping | Coverage at 100% accuracy (similarity 0.7) |
|---|---|---|---|---|
| w2v-BERT, zero-shot | 95.3% | 97.4% | 53.0 / 31.6 | |
| w2v-BERT fine-tuned | 96.8% | 99.4% | 36.8 / 30.7 | 87% |
| NeMo CTC fine-tuned | 96.2% | 99.1% | 32.9 / 31.6 | 85.9% |

Severe speakers: top-1 93.5%, worst speaker 80%.

## 5. System combination (research only)

Word-level majority vote (`src/rover.py`): w2v-BERT + NeMo + CDLI large 34.9 (-3.8 against w2v-BERT alone, -4.9 to -3.0); with language
model outputs 32.8; five systems including leophill 32.1. A best-of oracle reaches 27.9 to 30.9, so the models make partly different errors.
It costs several models at run time, so it is not a deployment recipe.

## 6. Where the errors come from

- **Conventions** (spacing and spelling variants learned from train transcripts, `src/variant_wer.py`): only about 2.5 points.
- **Error types** (`src/error_analysis.py`): near-miss substitutions (one or two letters off) 9 to 11 points, deletions 8 to 9, unrelated
  words 8 to 10, insertions about 4.
- **Repetitions:** about half of the text-prompt deletions are stutter repetitions written in the reference that models leave out.
  Fluent WER (`src/fluent_wer.py`, repetitions removed) is only about 1 point lower overall, about 4 on text prompts.
- **Rare words:** 10% of test words never occur in train and 68 to 77% of them are wrong (about 7 points); words seen 1 to 4 times are
  wrong half the time (about 5 points).
- **The speech itself:** even words seen 50+ times are wrong 20 to 24% of the time (11 to 13 points). Per-speaker WER ranges 27 to 51.
- **Cut clips:** the 549 clips stopped at 25 s score 38 to 40 against 34 to 37.

Every architecture from 120M to 1.55B lands at 37 to 43: the limit is the amount of stuttered training data and vocabulary, not the model.

## 7. Is more stuttered training data the answer? (learning curve)

Conformer-CTC, the same 10-epoch recipe, trained on a share of the train **speakers** (all clips of each kept speaker, drawn once with
seed 0; dev and test unchanged; `src/subset_manifest.py`, runner field `train_fraction`, 10 November 2026).

| Train share | Speakers | Hours | Test pooled WER | Per-utterance WER | CER (plain) | Dev WER |
|---|---|---|---|---|---|---|
| 25% | 12 of 46 | 12.8 | 44.8 | 47.0 | 15.6 | 48.1 |
| 50% | 23 of 46 | 23.0 | 41.5 | 43.7 | 14.1 | 44.4 |
| 100% | 46 | 47.7 | 38.6 | 39.3 | 13.1 | 43.7 |

About 3 WER points per doubling, and not flattening at the full training set: more stuttered training speech is the most direct way to
improve. Each step is close to the 3-point limit that 9 test speakers can resolve, and each share uses one draw of speakers, so the trend
is the finding, not the size of any one step. Training took 10 and 18 minutes on molab.

## 8. Other experiments

- **Personalisation** (`src/personalise_w2vbert.py`, adapt on a speaker's `extra` clips): no gain on two dev speakers (+1.1 to +2.3 points).
- **Code-switching** (`src/code_switch.py`): English and French words are about 0.35% of test words (3.7% of clips), wrong 57 to 86% of the
  time on 47 words. Swahili cannot be counted with word lists.
- **int8 w2v-BERT** (`src/export_int8.py`): 65% smaller, +0.5 pooled (-0.3 to +1.3) on 200 clips.
