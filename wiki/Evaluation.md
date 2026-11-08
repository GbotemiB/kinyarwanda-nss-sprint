# Evaluation

All scoring is in `src/scoring.py`; `src/zero_shot.py` runs a model on a split and writes a per-clip CSV and a summary row.

## Metrics

| Metric | Meaning |
|---|---|
| WER (word error rate) | (substitutions + deletions + insertions) / reference words. Can exceed 100% when a model adds many words. |
| CER (character error rate) | The same on characters. Forgives spelling and word-splitting differences. Always reported next to WER. |
| Pooled | All errors and words of all clips counted together; long clips weigh more. |
| Per-utterance | WER (or CER) per clip, capped at 1.0, then averaged. For severity groups, averaged per speaker first. |
| Loops | Clips whose output repeats itself: compression ratio of the text above 2.4 (caught all 17 baseline loops, no false alarms). |

Always say whether a number is pooled or per-utterance.

## Normalisers

- **Plain:** Whisper's `BasicTextNormalizer`, used for every model. CDLI's English model card scores this way, so English numbers use it.
- **CDLI-style (Kinyarwanda):** first unify apostrophe glyphs and remove the elision apostrophe, joining the words
  (`n'abantu` becomes `nabantu`), then `BasicTextNormalizer`. 45% of Kinyarwanda test references have an apostrophe; the step is worth
  about 6 points for the large model. Columns ending in `_cdli` use it. Compare with CDLI's Kinyarwanda numbers only through these columns.

## Decoding settings

Greedy decoding (`num_beams=1`, `do_sample=False`), one clip at a time. Whisper models decode up to 444 new tokens (Whisper's 448 minus
the prompt); a lower limit hides the cost of loops in pooled WER. CDLI's Kinyarwanda models use `language="sw"` (from their config);
`leophill/whisper-large-v3-sn-kinyarwanda` uses `sn` (Shona). Loops are fixed by decoding again with repetition limits; the plain greedy
text is kept as `prediction_raw` and scored in the `raw_*` columns.

## Reproducing CDLI's numbers

CDLI's Kinyarwanda Whisper large card reports 57% to 38%. The 38% is the **per-utterance** WER with the CDLI-style normaliser. Our runs:

| Model | Pooled WER (card / ours) | Per-utterance WER (card / ours) |
|---|---|---|
| CDLI Whisper large, Kinyarwanda | 72 / 72.8 | 38 / 38.7 |
| CDLI Whisper small, Kinyarwanda | 83 / 83.1 | 45 / 45.6 |
| CDLI Whisper large, English | 24 / 23.5 | 25 / 24.8 |

Per-speaker values match within 0.01 on average, except speaker RW013 (about 0.06 higher for both models; its references are spelled
syllable by syllable, so word spacing dominates).

## How far the numbers can be trusted

- **Speakers, not clips, are the unit.** Clips of one speaker are alike. Intervals come from a speaker bootstrap: resample the 9 speakers,
  then clips within them (`src/compare_runs.py`, `src/error_analysis.py`).
- **Absolute WER** carries about ±6 points (for example 38.7, interval 33.3 to 45.0).
- **Differences** between two systems on the same clips are tighter, but anything below about 3 points cannot be confirmed.
- **Training randomness:** the same training with three seeds moves pooled WER by 0.4 to 1.4 points ([Kinyarwanda results](Kinyarwanda-Results.md#seed-repeats)).
- **Severity groups** have 3 speakers each: describe them, never rank them.
- Prefer experiments with large expected effects, or add the 6 dev speakers to comparisons.

## Comparing two runs

```
pixi run python src/compare_runs.py --baseline results/zero_shot/<a>.csv --tuned results/zero_shot/<b>.csv
```

Prints pooled and per-utterance WER and CER for both, per-speaker values, the error breakdown (substitutions, deletions, insertions),
deletions by clip length, and speaker-bootstrap intervals for each difference.
