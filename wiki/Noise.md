# Noise

The CDLI recordings are quiet indoor audio, so clean test results are the best case. These experiments answer two mentor questions: how
much do the models lose in noise, and does training with noise help?

## Terms

- **SNR (signal-to-noise ratio), in dB:** how much louder the speech is than the noise. Each 10 dB is 10 times more power. 20 dB is quiet
  background, 10 dB noticeable noise, 5 dB loud noise, 0 dB speech and noise equally loud.
- **White noise:** an even hiss, generated.
- **Babble:** four other speakers talking at once, each brought to the same loudness.
- **DEMAND:** public recordings of real noise (Thiemann et al. 2013, CC BY 4.0), channel 1 at 16 kHz. Testing uses cafeteria (PCAFETER) and
  street traffic (STRAFFIC).

## Method (`src/noise_eval.py`)

200 stratified test clips per language; clean, then each noise type at 20, 10, 5 and 0 dB (17 conditions). Noise is mixed over the whole
clip at the asked SNR, seeded per clip so every model hears the same audio. Babble at test time uses other test speakers from the same
sample (never the target speaker). Summaries: `results/noise_ky_summary.csv`, `results/noise_en_summary.csv`.

## Results without noise training (pooled WER)

| Condition | NeMo CTC, Kinyarwanda (CDLI-style) | CDLI Whisper small, Kinyarwanda (CDLI-style) | FastConformer, English |
|---|---|---|---|
| clean | 37.0 | 44.6 | 27.0 |
| white 0 dB | 62.6 | 83.0 | 54.2 |
| babble 10 dB | 65.0 | 68.0 | 34.0 |
| babble 0 dB | 120.3 | 153.3 | 81.5 |
| cafeteria 0 dB | 61.0 | 81.9 | 48.9 |
| traffic 0 dB | 44.2 | 55.2 | 32.3 |

Babble is by far the worst: models also transcribe the background talkers, so WER passes 100% (insertions). Whisper also loops in noise
(80 of 200 clips at babble 0 dB). Traffic hardly hurts.

## Noise-augmented training (`src/make_noisy_manifest.py`)

Half of the train clips are replaced once by a noisy copy: white, babble of four other train speakers, or DEMAND restaurant, bus, public
square and kitchen, at an SNR drawn between 0 and 20 dB. Test environments (cafeteria, traffic) are never used in training, and train babble
comes from train speakers only. Dev stays clean. Same 10-epoch protocol. Runner fields `noise_aug: true` and `noise_eval: true`.

| Condition | NeMo Kinyarwanda, clean-trained / noise-trained | FastConformer English, clean-trained / noise-trained |
|---|---|---|
| clean (200 clips) | 37.0 / 37.2 | 27.0 / 26.5 |
| clean (full test) | 38.6 / 38.5 | 26.6 / 26.5 |
| babble 10 dB | 65.0 / **41.9** | 34.0 / 29.4 |
| babble 5 dB | 91.5 / **50.3** | 48.9 / 34.2 |
| babble 0 dB | 120.3 / 80.3 | 81.5 / 55.6 |
| white 0 dB | 62.6 / 56.4 | 54.2 / 45.9 |
| cafeteria 0 dB | 61.0 / 53.6 | 48.9 / 40.3 |
| traffic 0 dB | 44.2 / 44.1 | 32.3 / 31.3 |

- No cost on clean speech, large gains in noise, most in babble (CER at babble 10 dB: 35.7 to 13.5 for Kinyarwanda).
- Intervals were not computed. Gains of 8 to 40 points at 0 to 10 dB are far above the noise floor; gains under 2 points (traffic, 20 dB) are not.
- The noise-trained models are the app's models: `oluwagbotty/nemo-ctc-ky-ft-10ep-noise` and `fastconformer-ctc-en-ft-10ep-noise`.

## Practical notes

- Run with `--device cuda` on a GPU: minutes instead of hours. The device changes speed, not what is measured.
- Zenodo serves DEMAND at about 50 KB/s. Copy `data/noise/*_ch01.wav` to a new machine instead of downloading.
