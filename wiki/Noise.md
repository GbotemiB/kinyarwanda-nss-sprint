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

## Audio cleaning before recognition (`src/noise_eval.py --denoise`)

The mentors asked for a "before and after" with a denoiser in front of the model (12 and 14 November 2026). Two denoisers, the same 200
clips and 17 conditions, both 8-bit app models; change = WER with cleaning minus WER without (CDLI-style pooled WER, speaker-bootstrap
interval). Tables: `results/analysis/denoise_noisereduce_ky.csv`, `results/analysis/denoise_deepfilter_ky.csv` (`src/denoise_compare.py`).

- **noisereduce** (spectral gating, non-stationary mode, MIT), about 0.06 s per clip.
- **DeepFilterNet3** (neural, through its release program v0.5.6 at 48 kHz), about 1.3 s per clip.

| Condition | Noise-trained model: without / noisereduce / DeepFilterNet3 | Clean-trained model: without / noisereduce / DeepFilterNet3 |
|---|---|---|
| clean | 37.3 / 42.3 (+5.0, +1.9 to +8.5) / 41.3 (+4.0, +1.4 to +8.8) | 37.2 / 41.4 (+4.2) / 42.1 (+4.8) |
| white 0 dB | 56.6 / 69.9 (+13.3) / 75.7 (+19.1) | 62.2 / 72.4 (+10.1) / 75.8 (+13.5) |
| babble 10 dB | 42.6 / 49.0 (+6.3) / 55.3 (+12.6) | 64.2 / **52.2 (-12.0, -30.7 to -0.9)** / 58.9 (-5.3, -23.0 to +5.5) |
| babble 0 dB | 79.8 / 85.0 (+5.2, -9.0 to +13.8) / 90.0 (+10.1) | 119.5 / **92.3 (-27.2)** / **96.5 (-22.9)** |
| cafeteria 0 dB | 53.5 / 67.6 (+14.1) / 71.8 (+18.3) | 60.6 / 71.3 (+10.6) / 74.2 (+13.5) |
| street 0 dB | 44.1 / 51.6 (+7.5) / 51.6 (+7.5) | 44.7 / 53.9 (+9.2) / 52.8 (+8.1) |

- **Cleaning makes recognition worse almost everywhere,** also on clean speech, and CER rises the same way (white 0 dB, noise-trained:
  22.5 to 36.9 with noisereduce, 42.8 with DeepFilterNet3). The neural denoiser is worse than the simple one.
- **The only gain** is babble with the clean-trained model: the denoiser removes some of the background talkers' words. But the
  noise-trained model without cleaning is better still (babble 10 dB 42.6, 0 dB 79.8).
- **Decision:** noise-augmented training is the fix; the app uses no denoiser. A likely reason, not tested: denoisers are tuned for human
  listeners and remove or smear the acoustic detail the models rely on, more so for stuttered speech with blocks and prolongations.

## Practical notes

- Run with `--device cuda` on a GPU: minutes instead of hours. The device changes speed, not what is measured.
- Zenodo serves DEMAND at about 50 KB/s. Copy `data/noise/*_ch01.wav` to a new machine instead of downloading.
