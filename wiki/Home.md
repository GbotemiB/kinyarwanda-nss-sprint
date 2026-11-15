# Kinyarwanda speech recognition for people who stutter

Low-cost automatic speech recognition (ASR) for stuttered Kinyarwanda and Rwandan English, built for the Rwanda Innovation Sprint run by
CDLI (Centre for Digital Language Inclusion, UCL Global Disability Innovation Hub), September to November 2026.

**Question:** how might we build a low-cost, easy-to-use Kinyarwanda speech recognition tool that understands stuttered speech, helps people
who stutter communicate, and helps speech therapists track progress?

**Approach:** compare small models, fine-tune the best on stuttered speech, avoid the repetition loops of large Whisper models, make the
models robust to noise and small enough for a laptop or phone, and build a simple app with two uses: picking a known phrase (phrase mode)
and open transcription (free mode).

The app is not a diagnostic tool. It does not assess or diagnose any speech condition.

## Main results

Test split, 9 speakers per language. WER: word error rate, lower is better. Kinyarwanda uses CDLI's scoring (see [Evaluation](Evaluation.md)).

| Language | System | Parameters | WER | CER | CPU s per 15 s clip, 2 threads |
|---|---|---|---|---|---|
| Kinyarwanda | CDLI Whisper large (baseline, loops fixed) | 1.55 B | 39.9 | 13.7 | 16.7 |
| Kinyarwanda | NeMo Conformer-CTC fine-tuned, noise-trained, int8 (app model) | 0.12 B | 38.5 | 12.6 | 0.56 |
| Kinyarwanda | NeMo CTC + word language model | 0.12 B | 36.3 | 13.2 | about 0.6 |
| Kinyarwanda | w2v-BERT 2.0 fine-tuned + word language model (best single system) | 0.6 B | 34.8 | 11.5 | 7.1 |
| English | CDLI Whisper large (baseline) | 1.55 B | 23.5 | 15.7 | 16.1 |
| English | FastConformer fine-tuned, noise-trained, int8 (app model) | 0.12 B | 26.5 | 17.2 | 0.19 |
| English | Parakeet-CTC 0.6B fine-tuned + word language model | 0.6 B | 24.2 | 16.7 | 1.5 |

- A 120M-parameter CTC model fine-tuned on stuttered Kinyarwanda is as accurate as CDLI's 1.55B Whisper large, never loops, and is about
  30 times faster on a two-thread CPU (one benchmark for all models, Apple M1 Pro; see [Speed and deployment](Speed-and-Deployment.md)).
- Phrase mode picks the right read sentence 96 to 97% of the time (99% in the top 5), although about a third of the words are wrong.
- Training with noise added keeps clean accuracy and roughly halves the damage from background talkers (WER 65.0 to 41.9 at 10 dB).
- The app runs entirely on a phone: the int8 model in the browser transcribes 4 s of speech in about 0.5 s on an Android phone, and works
  offline after a one-time download ([Web app](Web-App.md)).
- With 9 test speakers, gaps under about 3 WER points cannot be confirmed.

## Pages

| Page | What it covers |
|---|---|
| [Data](Data.md) | The CDLI datasets, splits, quirks and the rules for using them |
| [Evaluation](Evaluation.md) | Metrics, normalisers, loops, speaker-bootstrap intervals, how far numbers can be trusted |
| [Kinyarwanda results](Kinyarwanda-Results.md) | Zero-shot comparison, fine-tuning, language models, system combination, error analysis |
| [English results](English-Results.md) | Zero-shot sweep of small models, fine-tunes, language models |
| [Noise](Noise.md) | Noise robustness and noise-augmented training |
| [Speed and deployment](Speed-and-Deployment.md) | CPU speed and memory, ONNX export, int8 |
| [Web app](Web-App.md) | The installable offline app: the model runs in the phone's browser; live at speak-easy-amber.vercel.app |
| [Laptop app](App.md) | The first prototype (local server), phrase lists, read aloud |
| [Reproduce](Reproduce.md) | Commands, machines and settings behind every table |
| [Lessons and limits](Lessons-and-Limits.md) | What went wrong, gotchas, and the limits of every claim |

## Models

Trained models are on Hugging Face under [oluwagbotty](https://huggingface.co/oluwagbotty), each with a model card (data, settings, test
results, limits, CDLI attribution). Per-clip result files hold test transcripts and stay private.

## Attribution

Data sourced from the CDLI Non-Standard Speech Dataset, Centre for Digital Language Inclusion, UCL, 2025. This project was funded by UK
International Development through the AT2030 Programme with support from Google.org.
