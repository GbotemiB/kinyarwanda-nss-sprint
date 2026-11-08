# Data

Both datasets are gated on Hugging Face. Request access and accept the CDLI terms first.

| | Kinyarwanda | Rwandan English |
|---|---|---|
| Repository | `cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0` | `cdli/rwandan_english_nonstandard_speech_v1.0` |
| Hours / recordings / speakers | 61.7 / 14,739 / 61 | 32.7 / 7,592 / 44 |

Both were recorded in Rwanda in 2026, indoors with low noise, on a tablet app, one utterance at a time from picture prompts (free
descriptions) and text prompts (read sentences). Every recording was transcribed twice by certified speech-language pathologists. The
English speakers are a subset of the Kinyarwanda speakers.

## Speakers (Kinyarwanda)

- Speech condition: stuttering 52, dysarthria 3, typical 3, phonological 2, dysphonia 1.
- Severity: moderate 25, mild 22, severe 11, typical 3.
- Age: mostly 18 to 30, no children. Gender: 44 male, 17 female.

## Splits

| Split | Kinyarwanda clips / speakers | English clips / speakers | Who |
|---|---|---|---|
| train | 11,536 / 46 | 5,259 / 29 | stuttering and every other condition |
| dev (`validation`) | 518 / 6 | 543 / 6 | stuttering only, 2 mild, 2 moderate, 2 severe |
| test | 1,169 / 9 | 1,115 / 9 | stuttering only, 3 mild, 3 moderate, 3 severe |
| extra | 1,516 / 15 | 675 / 15 | the dev and test speakers, other prompts |

- No speaker is in train and in dev or test.
- `extra` is only for personalisation (adapt on a test speaker's extra clips, evaluate on their test clips). Never train on it when
  reporting test or dev results.
- 8 of the 44 English speakers are in a different split in the two datasets. Never train on one language and test on the other (or train
  on both) without handling them.

## Prompts

- 300 prompts: 200 text prompts (fixed sentences, read aloud) and 100 picture prompts (free descriptions).
- Every dev, test and extra prompt also appears in train. For text prompts that means the same sentence; for picture prompts only the same
  picture, not the same words.
- Phrase mode fits text prompts only (340 of 1,169 Kinyarwanda test clips). Picture clips (71% of test, about 23 s on average) are open
  speech. Never report phrase-mode results on picture prompts, or open-vocabulary results from text prompts.

## Quirks

- 24% of clips stop at about 25 s (the app's limit), almost all picture prompts. Speech may be cut off.
- Transcripts are verbatim: stutter repetitions are written out ("mu mu mu mwaka"). Blocks and prolongations are not visible in text.
- Trailing spaces in `speaker_id`: always `.strip()`. "Unkown" in the etiology column. Row 9854 has notes in `recording_device` (ignore it).
- Repetition rule for analysis: use a stoplist of short real words (`mu, i, ku, ni, na, u, a, ya, ka, ba, ha, kwa, nk, no`) so that
  "mu muhanda" is not counted as a stutter (`src/phrase_match.py`).
- Speaking rate tracks severity (median words per second on clips under the cap): typical 0.91, mild 0.71, moderate 0.50, severe 0.45.

## Rules (CDLI terms and project rules)

- The dataset and its transcripts must not be shared. Per-clip result files hold transcripts, so they are git-ignored and kept in a private
  Hugging Face repo. Only summary tables are committed.
- Trained models may be published with the CDLI attribution statement and the dataset link.
- Never try to re-identify speakers, and never build voices that copy a speaker.
- No diagnosis claims anywhere.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0",
                  data_files={"test": "data/test-*.parquet"}, split="test", verification_mode="no_checks")
```

Resample to 16 kHz mono. `src/data.py` wraps loading, stratified sampling (`select_clips`) and speaker metadata.
