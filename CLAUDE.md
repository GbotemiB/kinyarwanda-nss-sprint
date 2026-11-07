# CLAUDE.md — Kinyarwanda Stuttering ASR (Rwanda Innovation Sprint)

This file gives Claude Code the full project context. Read it at the start of every session.
Last updated: 6 November 2026 (CDLI numbers reproduced, fine-tuning on Colab, Kaggle and molab, wandb tracking, NeMo CTC and RNN-T results, KenLM models built, best models public on Hugging Face).

---

## 0. Rules for Claude Code (read first)

1. **Never make git commits or push.** Make the file changes and leave committing to Emmanuel.
2. **Small, working, iterative steps.** Test on a small sample (20–50 clips) before any full run. Give concise, direct fixes when debugging.
3. **Simple, basic English** in all writing and comments. Spell out acronyms the first time. No exaggeration.
4. **Never commit or print** audio, Hugging Face tokens or the CDLI API key. Keep secrets in a git-ignored `.env`.
5. **No speaker overlap** between training and evaluation. **Never train on `extra`** when reporting `test` or `dev` results.
6. **Never try to re-identify speakers** (CDLI Terms & Conditions).
7. **No diagnosis claims** anywhere (code, docs, app text).
8. **No co-author or Claude attribution lines** in commit messages or PR descriptions (Emmanuel's decision, 7 Nov 2026).

## 1. Project summary

- **Lead:** Emmanuel Bolarinwa, MS in Engineering Artificial Intelligence (MSEAI) student at CMU-Africa, Kigali. Experienced with ASR fine-tuning (Whisper, Omnilingual ASR) for Yoruba.
- **Sprint:** Rwanda Innovation Sprint, run by CDLI (Centre for Digital Language Inclusion) at UCL's Global Disability Innovation Hub.
- **Focus (decided): stuttering.** The CDLI Kinyarwanda data is mainly young adults who stutter (section 4).
- **Project name in the sprint table:** "Low-cost automatic speech recognition for stuttered Kinyarwanda speech". **Track:** Research and Modeling (product later).
- **Goal:** a small, low-cost Kinyarwanda speech recognition model that works on stuttered speech and runs on ordinary devices, plus a simple app.
- **Hard constraint:** low cost and easy to deploy. Prefer small models, CPU inference, quantisation, offline use.

## 2. Key dates

| Date | What | Status |
|---|---|---|
| Sept 30, 2026 | Session 1: intro to ASR, CDLI datasets and models | Done |
| Oct 3, 2026 | First draft of problem statement | Past |
| Oct 10, 2026 | Final problem statement | Past |
| Oct 14, 2026 | Session 2: inference, evaluation, Kinyarwanda-specific issues | Past — add notes if available |
| **Oct 28, 2026** | **Session 3: fine-tuning your own model** | Upcoming |
| **Nov 11, 2026** | **Session 4: technical support** | Upcoming |

Sprint contacts (from slides): Katrin Tomanek (k.tomanek@ucl.ac.uk), Elizabeth (odhiambogathoni@gmail.com), Dan (majyamberedan@gmail.com).

## 3. Compute setup

| Machine | Use it for | Notes |
|---|---|---|
| **MacBook Pro M1 Pro, 32 GB** | Daily development with Claude Code; testing any model on small samples; **CPU speed tests** for the cost table | PyTorch uses the M1 GPU via MPS. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`. fairseq2 / Omnilingual ASR supports Apple Silicon. NeMo may be awkward to install; if so, use the Windows laptop. M1 Pro is faster than budget hardware: also time with limited CPU threads (e.g. `torch.set_num_threads(2)`). Do not run Whisper large-v3 on the full test set here. |
| **Windows laptop, NVIDIA RTX 3060 (about 4 GB GPU memory — confirm with `nvidia-smi`; laptop 3060s are often 6 GB)** | Zero-shot tests of small models; fine-tuning the smallest models | Use **WSL2 + Ubuntu** (fairseq2 does not support Windows natively; NeMo is Linux-first). Install the NVIDIA driver on Windows only. Keep project and HF cache inside Ubuntu (`~/`), not `/mnt/c`. Needs 20–30 GB free disk. Keep plugged in, high-performance mode. |
| **Google Colab (free T4, 16 GB)** | Whisper large-v3 runs; fine-tuning models of 300M+ parameters | Claude Code cannot drive Colab directly. Workflow: Claude Code writes and tests scripts on the Mac → Emmanuel commits and pushes → clone and run in Colab → bring results CSV back. Save results and HF cache to Google Drive (sessions disconnect). Kaggle (2 x T4, 12 h sessions) is used for fine-tuning with `torchrun`: `notebooks/kaggle_finetune_unattended.ipynb` (start it with Save Version, Save & Run All, so it stops by itself). Keep the Hugging Face cache on the local disk, not on Drive: a model downloaded to Drive came out corrupted. |
| **molab (marimo cloud notebooks)** | Fast experiments, CPU benchmarks of NeMo (the Mac cannot install NeMo) | NVIDIA RTX PRO 6000 Blackwell (98 GB), 20 CPU cores, 168 GB RAM, Python 3.13, torch 2.11 with CUDA 13 already installed. Notebooks `notebooks/molab_probe.py`, `molab_smoke.py`, `molab_nemo.py`, `molab_nemo_cpu.py` (one button each, tokens typed into masked boxes). A full NeMo fine-tune of 6 epochs took 22 minutes (119 minutes on Kaggle 2 x T4). Gotchas: set `PYTHONPATH` to the repo `src/` (done in the notebooks); hold torch fixed with a pip constraints file when installing NeMo; the wandb key must belong to the account that owns the entity; files may not survive a restart, so outputs go to a private Hub repo. GPU time limits are not known yet. |
| **Modal GPU (promised by organisers, not yet received)** | All heavy jobs once available | Modal jobs launch from a local Python script, so Claude Code on the Mac can run them directly. |

What fits on about 4 GB: zero-shot NeMo Conformer (120M), Omnilingual CTC 300M, Whisper small, w2v-BERT 2.0 (600M, fp16, small batches), probably Whisper large-v3-turbo (batch 1–2). Fine-tuning NeMo Conformer; maybe Whisper small (decoder frozen, gradient checkpointing, 8-bit optimiser). Anything else → Colab/Modal. Whisper large-v3 zero-shot → Colab.

## 4. Data

| | Kinyarwanda | Rwandan English |
|---|---|---|
| Repo | `cdli/rwandan_kinyarwanda_nonstandard_speech_v1.0` | `cdli/rwandan_english_nonstandard_speech_v1.0` |
| Access | **Granted** | **Granted** (checked 24 Oct 2026) |
| Hours / recordings / speakers | 61.7 / 14,739 / 61 | 32.7 / 7,592 / 44 |

Both: recorded in Rwanda in 2026, indoors, low noise, tablet app, one utterance at a time from **picture and text prompts**; transcribed twice by certified speech-language pathologists (SLPs). Same speakers in both languages (not all spoke English).

### Kinyarwanda dataset facts (our analysis)

Files: `data/{train,validation,test,extra}-*.parquet`, `metadata.csv` (14 columns incl. `split`), `speaker_metadata.csv` (61 rows), `README.md`.

- **Impairment:** Stuttering 52, Dysarthria 3, Typical 3, Phonological 2, Dysphonia 1. **No cerebral palsy.**
- **Severity:** Moderate 25, Mild 22, Severe 11, Typical 3. **Age:** mostly 18–30; no children. **Gender:** 44 male, 17 female.

| Split | Utterances | Speakers | Who |
|---|---|---|---|
| train | 11,536 | 46 | 37 stuttering + all dysarthria, dysphonia, phonological, typical |
| test | 1,169 | 9 | stuttering only, 3 mild / 3 moderate / 3 severe |
| dev (`validation`) | 518 | 6 | stuttering only, 2 / 2 / 2 |
| extra | 1,516 | 15 | **same speakers as test + dev**, different prompts |

- No speaker overlap between train and test/dev.
- `extra`: use **only for personalisation** (adapt on a test speaker's extra, evaluate on their test).
- 300 unique prompts: 200 **text prompts** (fixed sentences that speakers read; about 12 distinct stutter-variant transcripts per prompt in train) and 100 **picture prompts** (free descriptions; in train about 40 recordings with 40 different transcripts per prompt). Every test/dev/extra `prompt_id` also appears in train, but for picture prompts that only means the same picture, not the same words (found 2 Nov 2026).
- **Phrase mode fits text prompts only** (340 of 1,169 test clips). Picture clips (71% of test, about 23 s long on average) are open-vocabulary speech for free mode. Do not claim phrase-mode results on picture prompts, and do not claim open-vocabulary results from text prompts.
- 3,568 clips (24%) stop at about 25 s (app limit); almost all picture prompts. Speech may be cut off. None over 30 s.
- **Transcripts are verbatim** with stutter repetitions ("mu mu mu mu mwaka"). Blocks and prolongations are not visible in text.
- **Speaking rate tracks severity** (median words/second, clips under cap): Typical 0.91, Mild 0.71, Moderate 0.50, Severe 0.45. Trim silence first.
- **Quirks:** trailing spaces in `speaker_id` (always `.strip()`); "Unkown" in etiology; row 9854 has SLP notes in `recording_device` (ignore that column).
- Repetition rule: use a stoplist of short real words (`mu, i, ku, ni, na, u, a, ya, ka, ba, ha, kwa, nk, no`) so "mu muhanda" is not counted as a stutter.
- Before joint two-language training: check speaker IDs are in the same split in both datasets.

## 5. Models

### Baseline (reference, not for deployment)
CDLI Whisper large-v3 (about 1.5B parameters):
- `ky_nss` = `cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0` (the same repo was renamed `..._rwandan_kinyarwanda_...`, same weights). CDLI reports 57% → 38% **per-utterance averaged WER**. Its pooled WER is 72%. See "Evaluation method" below.
- `ky_ss` = `cdli/whisper-large-v3_finetuned_kinyarwanda_standard_speech_v1.0` (about 17% on Afrivoice).
- Decode with **`language="sw"`** (from the model's own config).

### Why CTC models matter
CTC (connectionist temporal classification) models decode in one parallel pass, so they **cannot get stuck in repetition loops** like Whisper. They are also fast on CPU. They output what they hear (including repetitions), so the "intended sentence" needs cleaning or phrase matching.

### Candidate models — test in this order (zero-shot first, same scoring as baseline)

| # | Model | Size | Loops? | Notes |
|---|---|---|---|---|
| 1 | **w2v-BERT 2.0 Kinyarwanda** `badrex/w2v-bert-2.0-kinyarwanda-asr` | ~600M | No (CTC) | Trained on 1,000 h Digital Umuganda Kaggle Track B; in-domain WER < 8.4%; CC-BY-4.0. ONNX + int8 export: `OpenVoiceOS/w2v-bert-2.0-kinyarwanda-onnx` |
| 2 | **NVIDIA NeMo Conformer-CTC Large (Kinyarwanda)** `stt_rw_conformer_ctc_large` | ~120M | No (CTC) | ~2,000 h Common Voice; 18.22% WER / 5.45% CER on its test set. Smallest serious option. Licence CC-BY-4.0 (checked on Hugging Face) |
| 3 | **Omnilingual ASR CTC** (Meta) | 300M / 1B | No (CTC) | 1,600+ languages incl. Kinyarwanda; Apache 2.0; fairseq2 |
| 4 | **Whisper large-v3 Kinyarwanda** `leophill/whisper-large-v3-sn-kinyarwanda` (3rd place Kaggle Track A) | ~1.5B | Yes | Config shows 32 encoder and 32 decoder layers (full large-v3, 6.2 GB fp32), not turbo. Apache-2.0 |
| 5 | **Whisper small**, CDLI two-stage recipe | ~0.2B | Yes | CDLI released it: `cdli/whisper-small_finetuned_rwandan_kinyarwanda_nonstandard_speech_v1.0` (registered as `whisper-small-cdli`, 0.97 GB). Stage 1 typical Kinyarwanda, stage 2 stuttered speech. The model card says **all parameters** were fine-tuned (not a frozen decoder). Card: pooled WER 83%, per-utterance 45%. We reproduced both (section 6) |
| 6 | Simba-S (UBC-NLP, EMNLP 2025), MMS-1B-all | varies | check | Multilingual African; quick zero-shot only |
| ref | Sunbird Whisper large-v3 Kinyarwanda (1st place Kaggle Tracks B & C) | 1.5B | Yes | Strong comparison; too big to deploy |
| ref | mbazaNLP Coqui STT (`mbazaNLP/kinyarwanda-coqui-stt-model`) | tiny | No | 2022 TF Lite; "smallest possible" reference |

Skip: Omnilingual ASR LLM variants (add a 1.2B decoder; can loop); English-only leaders (Canary-Qwen, Parakeet) — no Kinyarwanda.

Kinyarwanda Whisper models (#4, ref) can replace stage 1 of the CDLI recipe: fine-tune directly on stuttered data.

Model-card error rates are on typical speech, not stuttering — our zero-shot test decides.

### Evaluation method (match CDLI)
- Test split; greedy decoding (`num_beams=1`, `do_sample=False`); Whisper `BasicTextNormalizer` for every model. Whisper models decode up to **444 new tokens** (the Whisper default of 448 minus the prompt). A lower limit hides the cost of loops in the pooled WER.
- **CDLI-style normaliser** (from their model cards): first unify apostrophe glyphs, remove the elision apostrophe and join the tokens (`n'abantu` becomes `nabantu`), then apply `BasicTextNormalizer`. 45% of test references have an apostrophe. In `src/scoring.py` the columns ending in `_cdli` use it. **Compare with CDLI numbers only through the `_cdli` columns**, and use the plain greedy text (`raw_*`) to match their decoding. Always say whether a percentage is pooled or per-utterance.
- Report **standard (pooled) WER, CER, per-utterance averaged WER** (cap 1.0; severity groups averaged per speaker first), **loop count**, model size, peak memory, time per clip on GPU **and CPU**.
- Loop check: compression ratio of the output text > 2.4 (caught all 17 baseline loops, no false alarms).

### Hosted CDLI API (sprint use only)
Max 30 s per clip. Key from `CDLI_API_KEY` env var; never commit. Not for the final product.
```bash
curl -X POST "https://whisper-endpoint-6vlovtu54a-ew.a.run.app/transcribe" \
  -H "X-API-Key: $CDLI_API_KEY" -F "wav=@sample.wav" -F "language=ky_nss" -F "use_word_timestamps=true"
```

## 6. Baseline results (`ky_nss`, our run, Colab T4, fp16, batch 16)

| Metric | Result |
|---|---|
| WER, all clips | 61.3% |
| CER, all clips | 22.9% |
| Per-utterance averaged WER | 44.7% |
| **WER / CER excluding 17 looping clips** | **45.6% / 14.1%** |
| WER vs fluent references (repetitions removed) | 61.1% |
| Speed / memory | 0.40 s per clip; 11 GB peak GPU |

Lessons:
1. **Loops:** 17 of 1,169 clips (1.5%) produce 15% of all predicted words; speaker RW002 had 10.
2. **Spelling and word-splitting differences** inflate WER ("uyumunsi" vs "uyu munsi"; reference typos). Always report CER.
3. Written repetitions in references barely matter; the difficulty is in the audio.
4. Severity groups have only 3 speakers each — no severity conclusions.
5. **CDLI's 38% is explained (4 to 5 Nov 2026).** It is the per-utterance averaged WER, scored with the CDLI-style normaliser (section 5). The old baseline above is correct under the plain normaliser (per-utterance 44.5% now). The apostrophe step is worth about 6 points for the large model. The pooled gap (our 61.3% against their 72%) came from our lower token limit: 17 loop clips decode up to 444 tokens. fp16, batching and the model version do not matter. See the reproduction table below.

### Reproduction of the CDLI model cards (test, 1,169 clips)

| Model and decoding | Pooled WER | Per-utterance WER |
|---|---|---|
| CDLI large, model card | 72 | 38 |
| CDLI large, ours (Colab T4, fp16, one clip at a time, plain greedy, 444 tokens, `_cdli` scoring) | 72.8 | 38.7 |
| CDLI small, model card | 83 | 45 |
| CDLI small, ours (Mac GPU, fp32, same settings) | 83.1 | 45.6 |

- Per-speaker per-utterance WER matches the cards within 0.01 on average (large 0.009). **One exception:** speaker RW013 is about 0.06 higher than the card for both models. Its references are spelled syllable by syllable (`ha ri i ki ra ro`), so word-spacing errors dominate. CDLI may have scored a different transcript version. Ask in the sprint.
- The committed `results/zero_shot/whisper-small-cdli.csv` used a 200-token limit (raw pooled 62.6 in the summary). With 444 tokens it is 83.1. The large model CSV used 444 tokens.
- Decoding the large model took 25 min on a Colab T4 (fp16, one clip at a time, median 0.94 s per clip, peak GPU memory 3.44 GB). The 11 GB figure in the baseline table above is for batch 16.

**Comparison under CDLI scoring (loop-fixed text, so loops do not dominate):**

| Model | Size | Pooled WER | Per-utterance WER | CER | Loops |
|---|---|---|---|---|---|
| CDLI large | 1.55B | 39.9 | 38.4 | 13.7 | 17 fixed |
| CDLI small | 0.24B | 47.6 | 45.2 | 17.5 | 17 fixed |
| w2v-BERT, zero-shot | 0.6B | 46.4 | 51.2 | 14.6 | 0 |
| w2v-BERT, fine-tuned 1 epoch | 0.6B | 39.8 | 42.2 | 12.0 | 0 |
| **w2v-BERT, fine-tuned longer (best checkpoint, step 1,250 of a 5-epoch setting)** | 0.6B | **38.7** | **40.7** | **11.7** | 0 |
| **NeMo Conformer-CTC, fine-tuned (molab, lr 1e-4, 6 epochs)** | 0.12B | 39.7 | 41.0 | 13.0 | 0 |
| NeMo Conformer-CTC, fine-tuned (Kaggle, lr 5e-5, 6 epochs) | 0.12B | 40.7 | 42.6 | 13.4 | 0 |
| NeMo Conformer-Transducer (RNN-T), fine-tuned (molab, lr 1e-4, 6 epochs) | 0.12B | 42.5 | 42.6 | 22.7 | 0 |

With the longer run, the fine-tuned w2v-BERT is **on par with CDLI large on pooled WER** (38.7 against 39.9, a difference that is not reliable, see the intervals below), with CER 11.7 against 13.7 and per-utterance WER 40.7 against 38.4 (intervals for these two were not computed), at about 40% of the size and with no loops. It is clearly better than CDLI small on pooled WER (8.9 points, interval -11.9 to -4.3 across speakers) but is 2.5 times larger. All rows are in `results/zero_shot_summary.csv`.

**NeMo Conformer-CTC (120M) is on par with w2v-BERT and CDLI large on test (5 Nov 2026).** Pooled WER 39.7 against 38.7 (w2v-BERT) and 39.9 (CDLI large). Differences across the 9 test speakers: NeMo minus w2v-BERT +1.0 (interval -0.8 to +3.3), minus CDLI large -0.2 (-3.7 to +4.7), minus CDLI small -7.9 (-11.9 to -2.5). So NeMo is on par with the first two and clearly better than CDLI small. CER 13.0 against 11.7 for w2v-BERT: no interval was computed, so do not claim a difference. At about one fifth of the size of w2v-BERT, with a 487 MB file and 0.05 s per clip on the molab GPU. CPU speed and memory are not measured yet. Earlier I expected NeMo to end 4 to 5 points behind, because its dev WER was higher (44.6 against 41.3 plain). On test the gap was about 1 point: dev has 6 speakers and is harder. Two runs: Kaggle `nemo-ctc-ft` (lr 5e-5, 2 x T4, 119 min, best dev val_wer 0.4709 at epoch 4; test CDLI-style 40.7 pooled, 42.6 per-utterance, CER 13.4; dev 45.9) and molab `nemo-ctc-lr1e-4` (lr 1e-4, one GPU, 22 min, best dev val_wer 0.4568, pretrained 0.6715). At equal steps the two dev curves differ by about 1 point, and on test the two runs differ by 1.0 pooled WER point (39.7 against 40.7), which is inside the noise, so the learning rate is not the limit. Possible reason for the good result, not tested: the model was pretrained on about 2,000 h of Kinyarwanda (Common Voice). The molab per-clip CSVs are in `results/zero_shot/nemo-ctc-lr1e-4.csv` and `results/zero_shot/validation/`.

## 7. Problem statement (final)

**Title:** Low-cost Kinyarwanda speech recognition for people who stutter.

**Question:** How might we build a low-cost, easy-to-use Kinyarwanda speech recognition tool that understands stuttered speech, helps people who stutter communicate, and helps speech therapists track progress?

Evidence: baseline numbers above ("in our tests"); speech therapists nearly absent in Rwanda, no training programme (Kumurenzi et al., 2022, summarising the 2021 Ministry of Health assessment); people who stutter are often cut off by speech recognition (Lea et al., 2023); Whisper hallucinates more with long pauses (Koenecke et al., 2024); **no Kinyarwanda tool recognises non-standard speech** (Rwandan autism apps — Menya Autism, Autism Aid App — do not recognise speech; Google Project Relate is English-only and closed to new users).

Approach: compare small models → fine-tune the best → remove loops → simple tool with two uses (person who stutters; therapist tracking). Success: WER, CER, loop rate, phrase-match accuracy, size, memory, CPU time.

Full referenced version: `Problem_Statement_Kinyarwanda_Stuttering_ASR.docx` (21 references).

## 8. What people who stutter told us (design rules)

Problems: lack of confidence, embarrassment, anxiety, palpitations, facial tension, running out of breath, rushed speech, topic changes, **swapping hard words for easier ones**, **going silent mid-sentence when a block comes**, losing words or spellings. Severity matters.

Design rules from this feedback:
- **Autocorrect without guessing:** clean up only what the person started to say.
- **Autocomplete the user controls:** suggest on screen; never speak a completion for them.
- **Do not cut people off on silence:** long silence timeout or tap-to-start / tap-to-finish.
- **Discreet by default:** text on screen; no "error" wording; show progress positively.
- **Settings by severity:** silence wait time, autocorrect strength, phrase mode vs free mode.
- **Whispered speech:** future research (no whispered data in CDLI).
- Breathing, palpitations, facial tension: outside the app's scope.

Still to record: how many people gave feedback and how it was collected.

## 9. Product and business

- **Phrase mode (main):** match output to the closest of ~50–100 everyday phrases; show large text; read aloud with Kinyarwanda text-to-speech.
- **Free mode:** open transcription with confidence.
- **Therapist view:** fluency progress (speaking rate) between sessions.
- **Delivery:** offline Android app or WhatsApp bot (decide later).
- **Business model:** free for people who stutter; grants first; then API/licence fees from organisations running Kinyarwanda voice services (telcos, banks, government, health chatbots) and therapist subscriptions.
- Canvas: `Business_Model_Canvas_Kinyarwanda_Stuttering_ASR.docx` / `.pdf`; live Mural board: https://app.mural.co/t/innovationcdliteamnil4273/m/innovationcdliteamnil4273/1791625888219/962f37008070830437887c13fdb40fec708b919a
- **Public models (6 Nov 2026):** `oluwagbotty/w2vbert-ky-ft`, `oluwagbotty/w2vbert-ky-ft-3ep` and `oluwagbotty/nemo-ctc-lr1e-4` are public on Hugging Face, each with a model card that has the CDLI attribution statement and the dataset link (the CDLI terms allow publishing trained models with that attribution; the dataset and transcripts must not be shared). Per-clip CSVs hold transcripts, so any repo that has them stays private.
- **To check:** CDLI data licence for commercial use; NeMo model licence; Common Voice sentence text licence (CC0 expected, used for the KenLM text).

## 10. Research plan

Done: data analysis; `ky_nss` baseline; zero-shot for w2v-BERT, Omnilingual 300M (50 clips) and both CDLI Whisper models; 38% gap explained; w2v-BERT 1-epoch fine-tune (twice, Colab and Kaggle, test WER 42.3 and 42.8, CER 12.5 and 12.8 under the plain normaliser).

Next (in order):
1. **Zero-shot comparison script** for all candidate models (section 5), same scoring; 20 clips per model on the Mac first, then the full test set (small models on the laptop GPU, large ones in Colab).
2. ~~Re-run the baseline with the loop fix; diagnose the 38% gap.~~ Done (section 6).
3. **CPU speed tests** on the Mac (full threads and limited threads) for every model, including int8 versions. Done on 5 Nov 2026 for the models that run on the Mac (table in section 15). Not done: Whisper large (6.2 GB), and the ONNX int8 w2v-BERT (no CPU kernel on the Mac, try Windows or Colab).
4. Fine-tune the best 1–2 small models on train (dev for checkpoint selection). Optional: KenLM language model for CTC spelling.
5. Phrase-match accuracy (closest-prompt matching on test).
6. Silence trimming with voice activity detection (VAD): effect on loops and speed.
7. Personalisation with `extra`.
8. Speaking-rate fluency check across speakers.
9. When English access arrives: cross-language comparison (same speakers).

## 11. Open decisions

1. Main user: person who stutters, therapist, or both.
2. Model output: verbatim, fluent, or both.
3. Phrase list content (with therapists and users).
4. Delivery: Android app or WhatsApp bot.
5. Which small model to fine-tune (after zero-shot comparison).

## 12. Decided NOT to do

Toddler sound classification for autism/cerebral palsy; voice as a swallowing (dysphagia) test; mapping muscle weakness from speech; building on the hosted API; the term "ESR"; leading with dysarthria/stroke/cerebral palsy. Early detection for community health workers is a future direction only.

## 13. Scripts so far

| Script | What it does |
|---|---|
| `explore_ky_dataset.py` | Lists repo files, loads metadata, peeks one example per split (streaming) |
| `analyze_ky_metadata.py` | Metadata analysis; saves `results/ky_metadata_merged.csv` (repetition rule has the "mu" bug — use the fixed rule) |
| `baseline_ky_nss.py` | Batched fp16 GPU baseline of `ky_nss`; CDLI-style scoring; loop detection and re-decoding; fixed repetition rule; saves `results/baseline_ky_nss_test.csv` |

## 14. Gotchas

- Load one split: `load_dataset(REPO, data_files={"test": "data/test-*.parquet"}, split="test", verification_mode="no_checks")`.
- Resample to 16 kHz mono. Audio may be a dict (`"array"`) or an `AudioDecoder` (`get_all_samples()`).
- Whisper: set decoding options on `model.generation_config`; use `dtype=` not `torch_dtype`; attention-mask / max_length warnings are harmless.
- Large-v3 fp16 batch 16 ≈ 11 GB; batch 8 if out of memory.
- `.gitignore`: `.env`, `data/`, `*.wav`, `*.mp3`, `*.flac`, `*.parquet`, checkpoints, HF cache.
- Results (metrics, predictions, no audio) → `results/` as CSV.

Layout:
```
kinyarwanda-nss-sprint/
├── CLAUDE.md
├── explore_ky_dataset.py
├── analyze_ky_metadata.py
├── baseline_ky_nss.py
├── src/            # zero-shot comparison, phrase matching, fine-tuning, benchmarks
├── notebooks/      # Colab runners
├── results/
├── data/           # git-ignored
└── .env            # git-ignored
```

## 15. Environment and smoke tests (24 to 27 October 2026)

- Environment: pixi (`pixi.toml`, `pixi.lock`). `pixi install` on Mac, `pixi install -e cuda` on Windows (WSL2) or Linux. Colab uses `pip install -r requirements.txt` (see `notebooks/colab_smoke.ipynb`).
- Samples: `pixi run python src/make_sample.py ky|en 20 4` writes 20 clips from 5 test speakers to `data/sample/<language>/` (git-ignored).
- Smoke test on 3 Kinyarwanda clips (`src/smoke_models.py`, results appended to `results/smoke_models.csv`):
  - `omni-300m-int8` (sherpa-onnx, 365 MB): works, about 1.2 s per clip on 4 CPU threads, 1.2 GB memory, no loops.
  - `w2vbert-ky` (PyTorch fp32, 2.3 GB, Mac GPU): works, about 1.1 s per clip.
  - `w2vbert-ky-int8` (ONNX, 584 MB): fails on the Mac. onnxruntime has no CPU `ConvInteger` kernel there. Not yet tried on Windows or Colab.
  - `whisper-tiny`: environment check only (poor on Kinyarwanda).
- Large Whisper models: `whisper-ky-cdli` was run on Colab on 4 Nov 2026 (section 6). `whisper-ky-leophill` is still to be run.
- These are 3-clip smoke tests, not WER results.
- Zero-shot comparison: `src/zero_shot.py <model> --n 50` (sample of the test split stratified by speaker and prompt type with a fixed seed, resumable, writes `results/zero_shot/<model>.csv` and `results/zero_shot_summary.csv`). Scoring is in `src/scoring.py`, clip reading in `src/data.py`. `src/config.py` detects Colab, Kaggle or local and picks the results folder and secret source. Notebook: `notebooks/colab_kaggle_zero_shot.ipynb`.
- **Sampling note (2 Nov 2026):** the first version of `--n 50` took the first rows per speaker, which are all text prompts. The 50-clip numbers from that version (`omni-300m-int8` 78.8% WER, `w2vbert-ky` 52.0%, `w2vbert-ky-qint8` 52.0%) are text prompts only and are not comparable to full-set numbers. The sampling is now stratified by speaker and prompt type. Those three 50-clip runs still need to be redone with the new sample.
- Full test set, `w2vbert-ky` (PyTorch fp32, Mac GPU, zero-shot): WER 49.7%, CER 15.2%, per-utterance WER 53.8%, 0 loops, 1,169 clips.
- Phrase matching (`src/phrase_match.py`, text prompts only, bank from train): `w2vbert-ky` top-1 95.3% and top-5 97.4% on 340 test clips; WER against the fluent reference 53.0% before and 31.6% after snapping to the phrase.
- **Fine-tuning w2v-BERT (3 to 5 Nov 2026):** `src/finetune_w2vbert.py` (train split only, dev for checkpoint choice, verbatim targets, test scored once at the end with `--eval_test`; never uses `extra`). Colab, 1 epoch: test WER 42.3%, CER 12.5%, per-utterance 44.4%, 0 loops (zero-shot 49.7 / 15.2 / 53.8), 3 h 45 min on one T4. Kaggle 2 x T4 (`torchrun`, effective batch 16 kept), 1 epoch: 42.8 / 12.8 / 44.6, 1 h 45 min. The two runs agree within noise. Severity (speaker-averaged per-utterance WER, 3 speakers each, do not over-read): mild 40.9, moderate 40.5, severe 51.0 (Colab run). Checkpoints go to a private Hugging Face repo with `--hub_model_id` and can resume in a new session with `--fetch_only`. Peak memory 13.8 GB per GPU at batch 2 per GPU (batch 4 can run out of memory on a T4).
- **Tracking:** `--wandb` logs numbers only (no transcripts, predictions or audio) to the private wandb project `kinyarwanda-nss-sprint`. The run name is the wandb run id, so every experiment needs a new `--run_name`. Keys (`WANDB_API_KEY`, `HF_TOKEN`) live in `.env` or Colab and Kaggle Secrets, never in the repo.
- **Notebooks:** `notebooks/colab_finetune.ipynb`, `notebooks/kaggle_finetune.ipynb` (interactive, with smoke tests), `notebooks/kaggle_finetune_unattended.ipynb` (commit run that stops by itself, has a `SMOKE` switch), `notebooks/colab_kaggle_zero_shot.ipynb`.
- **Longer run (4 to 5 Nov 2026, Kaggle, wandb run and Hub repo `w2vbert-ky-ft-3ep`):** the name says 3 epochs, but the setting was `--epochs 5` with early stopping (patience 4, evaluation every 250 steps). Best dev WER was at step 1,250 (41.3%, epoch 1.7). The next four evaluations did not improve (42.8 to 44.2%), so it stopped at step 2,250 after 5.7 h. Test (best checkpoint): WER 41.2%, CER 12.2%, per-utterance 42.8%, 0 loops (CDLI-style: 38.7 / 11.7 / 40.7). The gain over the 1-epoch runs is about 1 point (CER 0.3). Dev WER moves by about 1.5 points between evaluations and the test set has 9 speakers, so treat gains of this size with care.
- **CPU speed and memory (5 Nov 2026, Apple M1 Pro, 10 clips of 15 s on average from `data/sample/ky`, `results/cpu_benchmark.csv`).** Real-time factor (RTF) is decode time divided by audio time, below 1 is faster than real time. The 2-thread rows are a rough stand-in for a budget laptop, the M1 Pro is faster than that.

| Model | Weights | s per clip, 10 threads / 2 threads | RTF, 10 / 2 | Peak RAM | Test accuracy (CDLI-style pooled / per-utt WER, loop-fixed) |
|---|---|---|---|---|---|
| w2v-BERT fp32 (same cost for our fine-tuned model) | 2.3 GB | 6.7 / 8.9 | 0.55 / 0.65 | 3.4 GB | 38.7 / 40.6 (fine-tuned), 46.4 / 51.2 (zero-shot) |
| w2v-BERT, PyTorch dynamic int8 | 0.8 GB | 4.9 / 8.4 | 0.35 / 0.64 | 4.5 to 5.1 GB | fine-tuned model, 200 stratified test clips: pooled 35.6 against 35.0 for fp32 (+0.5, 95% interval -0.3 to 1.3), CER +0.4, per-utterance +0.1 |
| w2v-BERT int8, saved file (`src/export_int8.py`, loads directly) | 0.8 GB | 5.0 / 8.9 | 0.37 / 0.69 | 2.2 to 3.0 GB | same as the line above (identical transcripts on 10 clips) |
| Whisper small (CDLI) | 0.97 GB | 1.6 / 2.9 | 0.11 / 0.19 | 1.8 GB | 47.6 / 45.2 |
| **NeMo Conformer-CTC fine-tuned (fp32), measured on molab, not on the Mac** | 0.49 GB | 0.28 / 0.90 | 0.022 / 0.065 | 5.1 to 5.2 GB (see note) | 39.7 / 41.0 |
| Omnilingual 300M int8 (sherpa-onnx) | 0.37 GB | 2.2 / 2.2 | 0.16 / 0.17 | 1.2 to 1.3 GB | zero-shot only: 79.6% WER on 50 text clips, not comparable |

  - Everything is faster than real time on this Mac, even with 2 threads. w2v-BERT is the slowest (about 9 s for a 15 s clip at 2 threads), so free mode on long clips would feel slow on cheap hardware. Time grows with clip length for the CTC models, while Whisper pads every clip to 30 s (about 1.6 s per clip at any length).
  - Dynamic int8 on w2v-BERT cuts the weights by 65% (2.3 GB to 0.8 GB) with no clear accuracy loss (checked on the fine-tuned model, 200 clips, paired: 54% of clips have identical text, int8 is worse on 28 clips and better on 19). It is only faster with many threads (1.4 times at 10 threads, almost nothing at 2), and peak RAM is higher at load because the fp32 model is loaded first. Saving the int8 model once and loading that file fixes the RAM: `python src/export_int8.py` writes `runs/w2vbert-ky-ft-3ep/int8/` (812 MB, plain tensors, loads with `weights_only=True`), and the model `w2vbert-ky-ft-3ep-int8` loads it in 4 s with a peak of 2.2 to 3.0 GB, against 10 to 12 s and 4.5 to 5.1 GB when quantising on the fly. Speed is the same as the on-the-fly int8 model.
  - Trade-off: w2v-BERT is about 9 pooled WER points better than Whisper small at 3 to 4 times the CPU time. Omnilingual 300M int8 is the smallest and about as fast as Whisper small, but has not been fine-tuned. The open question was whether a small CTC model can reach w2v-BERT accuracy after fine-tuning. Answered on 5 Nov 2026: fine-tuned NeMo (120M) is on par with w2v-BERT on test pooled WER (39.7 against 38.7).
  - **NeMo CPU result (5 Nov 2026, molab, `notebooks/molab_nemo_cpu.py`, same 10 clips, fp32):** median 0.28 s per clip with 10 threads and 0.90 s with 2 threads, real-time factor 0.022 and 0.065, weights 486 MB. About 24 times faster than w2v-BERT fp32 at 10 threads (6.7 s) and about 10 times at 2 threads (8.9 s), and about 3 times faster than Whisper small at 2 threads (2.9 s). Caveats: this is a molab server CPU in a sandbox (20 cores, model name not reported), not the M1 Pro, so the ratios are rough. The other models were not run on molab. Peak RAM of 5.1 to 5.2 GB is much more than the 0.5 GB of weights. It includes the NeMo and torch imports and unpacking the `.nemo` file, and it is not explained yet, so do not quote it as the memory cost of a deployed model. Int8 or ONNX export of NeMo is not done.
- **Personalisation pilot (5 Nov 2026, Kaggle, `src/personalise_w2vbert.py`):** adapting the fine-tuned w2v-BERT on a speaker's `extra` clips (read sentences only) did **not** help on two dev speakers. CDLI-style pooled WER change (points, positive is worse): full weights +1.55 on average (RW005 -0.7, RW001 +3.8), top 4 layers +1.1, 25 clips only +2.25. Text prompts did not improve either. Only 2 speakers with about 80 to 90 clips each, so the numbers are noisy, but no variant showed a clear gain. Not expanded. If revisited: a much smaller learning rate, 1 to 2 epochs, fewer trainable weights, all 6 dev speakers.
- **How large a difference can we trust? (5 Nov 2026, bootstrap on the 1,169 test clips, pooled CDLI-style WER).** Resampling clips gives narrow intervals, but clips of one speaker are alike, so resampling the 9 speakers is the honest one. Absolute WER carries about plus or minus 6 points across speakers (long run 38.7, interval 33.3 to 45.0). Paired differences are tighter: fine-tuning against zero-shot is -7.7 (interval -15.1 to -3.5, solid); long run against 1 epoch is -1.1 (clips -1.7 to -0.4, speakers -2.6 to +0.2, probably real but not certain); long run against Whisper large (loop-fixed) is -1.2 (speakers -3.8 to +2.6, **not distinguishable**); long run against Whisper small is -8.9 (solid). So differences below about 3 points cannot be confirmed with 9 test speakers, and experiments expected to give 1 point cannot be judged. Prefer experiments with large expected effects, or add the 6 dev speakers for comparisons.
- **Phrase mode with the long-run model (340 text-prompt test clips):** top-1 96.8% and top-5 99.4% (query with repetitions removed), WER 36.8 before and 30.7 after snapping, 87% coverage at 100% accuracy at similarity 0.7 (severe speakers top-1 93.5%, worst speaker 80%).
- **Phrase mode with the fine-tuned NeMo model (340 text-prompt test clips):** top-1 96.2% and top-5 99.1% (query with repetitions removed), WER 32.9 before and 31.6 after snapping to the phrase, 85.9% coverage at 100% accuracy at similarity 0.7. About the same as w2v-BERT (96.8 / 99.4, 87%).
- **NeMo RNN-T (Conformer-Transducer) result (6 Nov 2026, molab `nemo-rnnt-lr1e-4`, lr 1e-4, 6 epochs, 24 min):** it is **not better than the CTC model**, so it is dropped. Test CDLI-style: pooled WER 42.5, per-utterance 42.6, CER 22.7, 0 loops, 0.07 s per clip on the molab GPU (CTC: 39.7 / 41.0 / 13.0, 0.05 s). Dev WER is the same as CTC (44.5 against 44.6), best dev 0.4535 at epoch 3. Pooled WER, RNN-T minus CTC (`src/compare_runs.py`, speakers resampled then clips): +2.8, interval +0.4 to +5.1 with the CDLI-style normaliser, and +1.8, interval -1.0 to +4.0 with the plain one. So RNN-T is probably not better, but the gap is under 3 points and is not firm. Only 2 of 9 speakers are better (RW002 and RW014, CDLI-style per-speaker pooled WER), 7 are worse. **The cause is deletions.** RNN-T drops words instead of getting them wrong: word deletions 20.1% against 9.0% for CTC, character deletions 18.1% against 6.2% (this is why CER is 22.7 against 13.0), 0.82 predicted words per reference word against 0.95, 11 empty predictions against none, and 87 clips with less than half of the reference words (CTC 7). It happens at every clip length (21% of words deleted on clips under 8 s, 22% on clips over 22 s). Reason not tested: the transducer may emit blank through the long pauses and blocks of stuttered speech. The pretrained RNN-T started better than pretrained CTC on dev (0.55 against 0.67), but ended no better. Picture prompts 45.5 and text prompts 37.1 pooled WER (CTC 43.6 and 36.2). RNN-T CPU speed was not measured, and is not worth measuring now. Per-clip CSVs are in the private repo `oluwagbotty/nemo-rnnt-lr1e-4`. Compare two runs with `src/compare_runs.py --baseline <csv> --tuned <csv>`, which now also prints the error breakdown (substitutions, deletions, insertions) and deletions by clip length.
- **Where the WER comes from, and system combination (7 Nov 2026, test, CDLI-style pooled WER).** *Conventions are a small part.* `src/variant_wer.py` learns spacing pairs (both `mu muhanda` and `mumuhanda` written in train, 277 pairs) and spelling pairs (similar words that differ between transcripts of the same text-prompt sentence in train, 805 pairs in 373 classes) from the TRAIN transcripts only, maps both forms to one, and scores again. WER drops by only 2.5 to 2.9 points (w2v-BERT 38.7 to 36.1, NeMo 39.7 to 37.2, Whisper large 39.9 to 37.0), 6 to 7% of the WER; spacing alone is about 1.8 points. Some learned pairs are real different words (`yacu`/`zacu`, `ibiciro`/`igiciro`, `ndashaka`/`nshaka`) and one class chains wrongly (`rwandair` mapped to `murwanda`), so this is a rough estimate; not CDLI-comparable. **The earlier claim that two thirds of the errors are conventions was too strong:** that analysis counted any similar-word substitution as a spelling variant. *Error types (word-aligned, share of WER):* near-miss substitutions (character similarity 0.75 or more) 10 to 11 points (25 to 28%), medium 7 points, unrelated words 8 to 10 points, deletions 8 to 9 points, insertions 4 points (w2v-BERT and NeMo alike). So most errors are real model errors, many one or two letters off, which a word language model may help with. *System combination (`src/rover.py`, word-level majority vote, pivot w2v-BERT):* w2v-BERT + NeMo + CDLI Whisper large 34.9 pooled / 36.1 per-utterance / CER 11.7, against 38.7 for w2v-BERT alone: -3.8 points, speaker bootstrap interval -4.9 to -3.0 (solid). With Whisper small instead of large 35.9 (-2.8, -4.0 to -1.9). Five systems 33.7 (-5.0, -7.1 to -3.6). Best-of oracle (picks the best system per clip using the reference, a ceiling, not a method): 30.9 for three systems. So the models make partly different errors. Combination costs two or three models at run time, so it is a research result, not a deployment recipe; the gap to the oracle suggests confidence-based combination or distillation as next steps. Only the `_cdli` columns are fair for combined outputs (they have no apostrophes). Outputs: `results/zero_shot/rover-*.csv`, `results/variants/`.
- **Small-model vote, error types and paper intervals (7 Nov 2026, test, CDLI-style).** *Small models only:* NeMo CTC + NeMo RNN-T + CDLI Whisper small (about 0.48B parameters together) vote to 37.2 pooled / 37.8 per-utterance / CER 13.1, against 39.7 for NeMo CTC alone (-2.4, speaker interval -3.9 to -1.4). The pivot matters: with RNN-T as pivot it is 38.4 (its deletions win ties). w2v-BERT + NeMo CTC + RNN-T: 36.5. The Kaggle NeMo run's per-clip CSV is not on the Hub, so it was not used. *Error types* (`src/error_analysis.py`, `results/analysis/test_*.csv`): every system has 12 to 14 deletion points on text prompts against 7 to 8 on picture prompts, and about half of the text-prompt deletions (6.6 to 7.2 points) are stutter repetitions written in the reference (`mu mu mu`) that the model leaves out (under 1 point on picture prompts). So the models smooth out repetitions in read speech despite verbatim training targets: good for a fluent product, an error for verbatim WER. Near-miss substitutions are the largest type overall (9 to 11 points). RNN-T: 20 deletion points, about 8 near-miss. *Absolute speaker-bootstrap intervals* (pooled WER): w2v-BERT 38.7 (33.4 to 45.2), NeMo CTC 39.7 (35.0 to 45.3), Whisper large 39.9 (34.2 to 46.2), three-system vote 34.9 (29.6 to 41.0); CER and per-utterance intervals are in the same file. `src/compare_runs.py` now also gives CDLI-style per-speaker columns and bootstrap intervals for CER and per-utterance WER. *`whisper-ky-leophill`* was trained with the Shona token (`sn`, model card), not Swahili: the registry now has a per-model `language` entry. Zero-shot run done on molab (`notebooks/molab_zero_shot.py`, 7 Nov 2026, per-clip CSV also in the private repo `oluwagbotty/zero-shot-results`): test CDLI-style **43.6 pooled (loop-fixed) / 69.6 raw / per-utterance 46.5 / CER 15.3, 29 loops** (raw greedy 69.6 shows the loops dominate the plain pooled number), 0.32 s per clip on the Blackwell GPU. Against CDLI Whisper large (fine-tuned on stuttered speech): +3.7 pooled (interval -1.4 to +10.4), +8.1 per-utterance (+2.6 to +14.3); against NeMo + mix LM +7.0 (+3.5 to +11.8). So a strong typical-speech Kinyarwanda Whisper (500 h) is clearly worse zero-shot than our small fine-tuned models: fine-tuning on stuttered speech matters more than more typical Kinyarwanda. Its error profile differs: insertions 9.1 points (others about 4 to 5, from loops and invented words), fewest deletions (5.8), and text prompts are its weakest (53.9). Five-system vote with it (NeMo+mix LM, w2v-BERT, Whisper large, leophill, NeMo greedy): 32.1 pooled, the best number so far (research only).
- **Why the WER stops near 35 to 40 (7 Nov 2026, test, CDLI-style; sub+del errors by how often the reference word occurs in train).** (1) *Sparse vocabulary:* train has only 102k words and 10.9k word types for an agglutinative language. 10% of test words never occur in train and 68 to 77% of them are wrong (about 7 WER points); words seen 1 to 4 times are 9% of words and 50% wrong (about 5 points). So rare words give about 12 points. (2) *Stuttered speech itself:* even words seen 50+ times in train (55% of test words) are wrong 20 to 24% of the time (11 to 13 points); per-speaker pooled WER ranges 27 to 51 (NeMo+LM 29 to 46). (3) *Clips cut at the 25 s app limit* (549 of 1,169 test clips): WER 38 to 40 against 34 to 37 for the others. (4) *References:* stutter repetitions dropped by every model (about 7 points on text prompts, about 2 overall) and spelling/spacing conventions (about 2.5). (5) *Evaluation:* 9 test speakers give about plus or minus 6 points on any absolute WER and hide changes under about 3 points. Every architecture (120M to 1.5B) lands at 37 to 43, and fine-tuning beats 500 h of typical Kinyarwanda (leophill), so the limit is the amount of stuttered training data and vocabulary, not the model. The 5-system oracle (27.9) shows the models still hold complementary information. Categories overlap and are not additive.
- **Final decoding results (7 Nov 2026; test, CDLI-style; table with speaker-bootstrap intervals in `results/analysis/final_headline.csv`).** **w2v-BERT + mix LM is the best single system: 34.8 pooled (30.2 to 39.8) / 35.3 per-utterance / CER 11.5** (alpha 0.2, beta -1.0 chosen on dev picture prompts; greedy 38.7, change -3.9, interval -6.4 to -1.9, 9 of 9 speakers better). w2v-BERT + cv LM 35.5. Against NeMo + mix LM (fine grid) -1.6 pooled (-2.8 to -0.4) and -2.3 CER (-3.4 to -1.1); against CDLI Whisper large -5.1 pooled (-8.1 to -1.7). *NeMo finer grid:* mix chose alpha 0.35, beta -0.5, test 36.3 (first grid 36.6; change -0.2, interval -0.8 to +0.3), so the first setting was already near the optimum; the dev surface is flat around it. cv kept alpha 0.3, beta 0.0 (37.7). *Word splits:* w2v-BERT's beam search without a LM is close to greedy (dev 41.1 against 41.9), NeMo's is 4 points worse (word splits at subword boundaries), so the split problem belongs to NeMo's subword vocabulary. The pyctcdecode warning "entries of length > 1" for w2v-BERT comes from the `[UNK]` label and is harmless. w2v-BERT's chosen beta -1.0 is the edge of its grid. *Fluent WER:* w2v-BERT + mix 34.8 verbatim, 34.0 both fluent; NeMo + mix (fine) 36.3 / 35.4. *Vote with LM outputs* (w2v-BERT+mix, NeMo+mix, Whisper large): 32.8 (research only). *CPU cost of the LM (molab, `notebooks/molab_lm_cpu.py`, 10 clips, same session):* NeMo greedy 0.27 s per clip (10 threads) / 0.86 s (2 threads); NeMo + mix LM 0.25 / 0.74; NeMo + cv LM 0.24 / 0.68, peak RAM 5.1 to 5.5 GB. The beam search adds no measurable time (the rows differ by run-to-run noise), +79 MB on disk and about +0.3 GB RAM. So for the app NeMo + LM costs the same CPU time as NeMo greedy; w2v-BERT + LM is 1.5 points better but about 9 s per clip on 2 threads (Mac table). CPU name not reported by the molab sandbox.
- **English baseline reproduced (8 Nov 2026, molab, run from the terminal with marimo pair; `notebooks/molab_zero_shot.py` with `LANGUAGE = "en"`, `src/zero_shot.py --language en`).** CDLI's English card scores with the plain `BasicTextNormalizer` (no apostrophe step), `language="en"`, greedy; so for English compare `raw_WER` and `raw_utt_WER` (plain normaliser, plain greedy text), never the `_cdli` columns. Results go to `results/zero_shot_en/` and `results/zero_shot_en_summary.csv` (also in the private repo `oluwagbotty/zero-shot-results`). Test, 1,115 clips, 9 speakers: **CDLI Whisper large (English) 23.5 pooled / 24.8 per-utterance (card 24 / 25)**, CER 15.7, 0 loops, 0.16 s per clip; severity per-utterance mild 19.8 / moderate 21.1 / severe 31.4 (card 20 / 21 / 31). **Base Whisper large-v3: 73.1 raw pooled / 41.6 per-utterance (card 75 / 42)**, 31 loops (37.7 pooled after the loop fix), CER 25.0. English is much easier than Kinyarwanda (23.5 against 72.8 raw pooled for the same CDLI recipe). Text prompts are harder than picture prompts in English (25.1 against 23.1 for CDLI; 50.0 against 34.1 for the base model). The English data: 32.7 h, train 5,259 clips / 29 speakers, dev 543 / 6, test 1,115 / 9, extra 675 / 15; 63% text prompts. All 44 English speakers are also in the Kinyarwanda data and 8 of them are in a different split in the two datasets: never train on one language and test on the other (or train on both) without handling them. CDLI has no Rwandan English small model. Next: zero-shot sweep of small English and multilingual models, then fine-tune the best two or three.
- **English small-model sweep, zero-shot (7 Nov 2026, molab, full test split, 1,115 clips, plain normaliser; `results/zero_shot_en_summary.csv`, per-clip CSVs in `results/zero_shot_en/` and the private repo `oluwagbotty/zero-shot-results`).** 16 models, none failed. Loop-fixed pooled WER / CER / per-utterance WER / per-utterance CER, raw pooled WER, loops: **CDLI Whisper small Ugandan English (244M) 37.7 / 23.8 / 41.2 / 27.0, raw 53.0, 7 loops** (best small model; same pooled WER as base Whisper large-v3 at one sixth of the size); CDLI Whisper small Kenyan English 41.8 / 27.1 / 45.8 / 31.1, raw 157.3, 70 loops; **Parakeet-TDT 0.6B v2 41.9 / 28.3 / 46.8 / 32.8, 0 loops**; **Parakeet-CTC 0.6B 45.3 / 26.9 / 50.6 / 31.6, 0 loops**; **NeMo FastConformer-CTC large (115M) 50.3 / 30.9 / 53.3 / 34.1, 0 loops**; Whisper small (multilingual, `en` token) 52.1 / 32.2, 92 loops; Whisper small.en 53.0 / 32.9, 108 loops; Distil-Whisper small.en 61.2 / 36.5, 85 loops; Whisper tiny and base (both kinds), Moonshine tiny and base and CDLI Kenyan tiny 69.5 to 81.3 WER, 166 to 211 loops for the Whisper ones; wav2vec2-base-960h 95.9 / 53.0. Read sentences are harder than picture descriptions for every model (CDLI Ugandan 51.9 against 33.5). The NeMo models never loop, small Whisper models loop a lot. Parakeet-TDT has better WER but worse CER than Parakeet-CTC (it may delete words, as the Kinyarwanda RNN-T did; not checked). moonshine-base gives empty output on many long clips: not a code bug (fp16 and fp32 identical, attention mask no help, 10 s chunks recover part of it). GPU memory 0.1 to 0.6 GB for the small models, 2.6 to 2.7 GB for the Parakeets. Speaker-bootstrap intervals not computed: gaps of a few points between the top models are not reliable. Registry names in `src/models.py` (English-only `.en` models use `english_only`, Moonshine has its own loader `HfMoonshine`). **Per-utterance CER** (`utt_CER`, `utt_CER_cdli`, capped at 1.0) and CER per prompt type (`text_prompt_CER`, `picture_prompt_CER`) are now in every summary row, and severity tables print WER and CER. Next: fine-tune FastConformer-CTC, Parakeet-CTC 0.6B, CDLI Whisper small Ugandan English, and Whisper small (base) on Rwandan English train.
- **Rwandan English fine-tunes (7 Nov 2026, molab Blackwell, train split only, checkpoint chosen on dev, test scored once with `src/zero_shot.py`, plain normaliser, loop fix).** Test (1,115 clips) pooled WER / CER / per-utterance WER / per-utterance CER, loops: **Whisper small from the CDLI Ugandan English model (`whisper-small-ug-en-ft`, 244M) 24.7 / 16.3 / 25.7 / 17.2, 1 loop** (raw pooled 27.3); Whisper small from base `openai/whisper-small` (`whisper-small-en-ft`) 26.0 / 17.5 / 27.4 / 18.7, 0 loops; **Parakeet-CTC 0.6B (`parakeet-ctc-en-ft`) 27.0 / 17.5 / 29.9 / 19.2, 0 loops**; **FastConformer-CTC 115M (`fastconformer-ctc-en-ft`) 28.3 / 18.1 / 31.3 / 20.0, 0 loops**; target CDLI Whisper large (1.55B) 23.5 / 15.7 / 24.8 / 16.7. Dev pooled WER: all four 33.4 to 34.2. Speaker-bootstrap intervals (`results/analysis/en_finetune_bootstrap.csv`, pooled WER, tuned minus baseline): Whisper-small-Ugandan-ft minus CDLI large +1.2 (+0.1 to +2.0; CER +0.6, -0.1 to +1.2; per-utterance +0.9, -0.5 to +1.9), so close to CDLI large at one sixth of the size; Whisper-small-base-ft minus CDLI large +2.5 (+1.3 to +3.9); Parakeet-ft +3.5 (+1.5 to +6.1); FastConformer-ft +4.8 (+2.8 to +7.6); Ugandan start minus base start -1.3 (-3.0 to -0.1); Parakeet minus FastConformer -1.3 (-2.4 to -0.3); fine-tuning gains -13.0 (Whisper Ugandan, -19.2 to -9.4) and -22.0 (FastConformer, -28.7 to -17.3). Read sentences stay harder than picture descriptions (Ugandan-ft 26.1 against 24.3, FastConformer-ft 34.9 against 26.3). Settings: NeMo lr 1e-4, 6 epochs, frozen batch norm, **bf16** (`--precision bf16-mixed`; fp16 gave nan loss for Parakeet within 5 steps; FastConformer works in both), 22 to 35 minutes each with scoring; Whisper (`src/finetune_whisper.py`) lr 1e-5, batch 16, 5 epochs, all weights, original transcripts as targets, dev WER every 200 steps, about 10 minutes each. Whisper dev WER during training starts above 100% (loops, 225-token limit, no loop fix) and falls steadily (Ugandan start 158 to 42, base start 183 to 33); dev loss rises from about epoch 2 while WER keeps falling, so choose checkpoints by dev WER, not loss, and do not stop Whisper runs early on a bad first evaluation. Weights in private repos `oluwagbotty/<run name>`; per-clip CSVs in `results/zero_shot_en/` and the private `oluwagbotty/zero-shot-results`. Not done: English language model, CPU speed of the fine-tuned models, ONNX export, fluent WER with an English repetition list.
- **English KenLM decoding (7 Nov 2026, molab, `src/lm_decode_run.py`, background job).** Corpora (`src/lm_corpus.py --language en`): `cv` = Common Voice English sentences (CC0, mostly Wikipedia), `mix` = cv + English train transcripts x20; 5-gram KenLM; alpha and beta chosen on 244 dev picture-prompt clips (plain normaliser), test decoded once. Both checks passed (greedy text equal to the saved run on all 1,115 test clips; beam search without a language model 1 to 2 points better than greedy on dev, no word splits). Test pooled WER / CER: **FastConformer greedy 28.3 / 18.1, + cv 26.8 / 17.4, + mix 25.6 / 17.4; Parakeet greedy 27.0 / 17.5, + cv 25.1 / 16.5, + mix 24.2 / 16.7** (CDLI Whisper large 23.5 / 15.7). **The cv model added nothing: dev chose alpha 0, so the cv rows are plain beam search** (Wikipedia text does not match picture descriptions or the prompts). mix chose alpha 0.2, beta 1.0 for both models; most of its gain is on text prompts (FastConformer 34.9 to 28.2), whose sentences are in the train transcripts (phrase-mode-like); picture prompts gain about 1.5 points (26.3 to 24.8). Speaker-bootstrap intervals not computed yet. Language models in the private `oluwagbotty/english-ngram-lms`, per-clip CSVs in the private results repo. The first ONNX export failed only because `onnxscript` was not installed in that molab session.
- **English intervals, ONNX and Mac CPU (7 Nov 2026).** Speaker bootstrap (`results/analysis/en_finetune_bootstrap.csv`, pooled, tuned minus baseline): **Parakeet + mix minus CDLI Whisper large: WER +0.7 (-0.4 to +1.9), tied**; CER +1.0 (+0.1 to +1.9), per-utterance WER +1.3 (-0.3 to +2.9). Parakeet + mix minus Whisper small (Ugandan start) -0.5 (-1.7 to +1.0), tied. FastConformer + mix minus CDLI large +2.1 (+0.9 to +3.6), worse. mix against greedy: Parakeet -2.8 (-5.0 to -1.1), picture prompts only -1.5 (-3.1 to -0.5) with CER -0.1 (-0.7 to +0.3), so on free speech the language model fixes word choice and spacing, not spelling; FastConformer the same (-2.7 all, -1.5 picture). cv against greedy (plain beam search, alpha 0): Parakeet -2.0 all, -0.8 picture. **ONNX:** both NeMo English models exported (FastConformer 486 MB, Parakeet 2.48 GB with the weights file), greedy text identical to NeMo on 50 of 50 English test clips (largest log-probability difference 0.0023 and 0.0044), private repos `oluwagbotty/<run>-onnx`, registry `fastconformer-ctc-en-onnx` and `parakeet-ctc-en-onnx`. **NeMo 3.0 gotcha:** `normalize_batch` runs `torch.any(seq_len == 1).item()` when a GPU is visible, which `torch.export` cannot trace; `src/export_nemo_onnx.py` now hides the GPU (the export always ran on the CPU copy). **Mac M1 Pro CPU, 10 English sample clips (155 s of audio), `src/cpu_benchmark.py --language en`, s per clip at 10 / 2 threads, peak RAM:** FastConformer ONNX 0.35 / 0.36 (RTF 0.022 / 0.023), 1.1 GB; Parakeet ONNX 0.85 / 1.64 (RTF 0.055 / 0.102), 3.1 GB; Whisper small Ugandan-start fine-tune 1.46 / 2.83 (RTF 0.09 / 0.22), 1.8 GB; Whisper small base-start 1.55 / 2.86, 1.8 GB. FastConformer hardly slows at 2 threads (Parakeet does, so the thread limit works); it is about 8 times faster than Whisper small at 2 threads for 1 to 3.6 more WER points. Language model CPU cost not measured for English (no measurable time on Kinyarwanda). **Best epochs:** FastConformer epoch 1 of 5 (early stop), Parakeet 3 of 6, Whisper base-start 3.65 of 5 (dev WER rose after), Whisper Ugandan-start 4.9 of 5 (still flattening), so only the Ugandan-start Whisper was re-run longer (`whisper-small-ug-en-ft-10ep`, 10 epochs). **Result: no gain.** Early stop at epoch 7.3, best dev at 5.5; test 24.7 / 16.3, per-utterance 25.7 / 17.3, 0 loops (5 epochs: 24.7 / 16.3, 1 loop); dev 33.7 / 23.6 (33.9 / 23.8). The in-training dev WER kept falling only because loops faded (that dev decode has no loop fix and a 225-token limit), so it overstated the room left. This run is marked done in its Hub repo for the runner.
- **NeMo exported to ONNX (7 Nov 2026, `src/export_nemo_onnx.py`, `notebooks/molab_nemo_onnx.py`, run from the terminal with marimo pair).** One ONNX graph from raw 16 kHz audio to log probabilities (NeMo front end + encoder + decoder), so a device needs only onnxruntime. The legacy torch exporter fails on the complex STFT; the newer exporter (dynamo) at opset 18 works (opset 17 fails on Pad). Files: `model.onnx` (3 MB graph) + `model.onnx.data` (506 MB weights) + `labels.json`, private repo `oluwagbotty/nemo-ctc-lr1e-4-onnx`, registry model `nemo-ctc-onnx`. Check on molab, 50 test clips: same greedy text as NeMo on 100%, largest log-probability difference 0.0021. On the Mac, 20 test clips: 19 of 20 identical to NeMo greedy, WER 42.4 against 42.9. **Mac CPU (M1 Pro, the same 10 clips as the other rows): 0.43 s per clip with 10 threads, 0.81 s with 2 threads (real-time factor 0.032 / 0.061), peak RAM 1.6 GB, loads in 1.3 s.** So on the same machine NeMo ONNX is about 11 times faster than w2v-BERT int8 at 2 threads (8.9 s), 3.5 times faster than Whisper small (2.9 s), and uses 1.6 GB instead of the 5 GB NeMo itself needed. The KenLM beam search adds no measurable time (molab). Not tried: int8 ONNX.
- **Fluent WER (7 Nov 2026, `src/fluent_wer.py`, `results/analysis/test_fluent_wer.csv`).** Written stutter repetitions removed with the `phrase_match.fluent` rule, CDLI-style normaliser. Overall the effect is small: NeMo + mix LM 36.6 verbatim, 36.0 fluent reference, 35.6 both fluent; w2v-BERT 38.7 / 38.1 / 38.0; Whisper large 39.9 / 39.4 / 38.9. On text prompts it is larger: NeMo + mix LM 32.1 / 28.1 / 27.6, Whisper large 32.5 / 28.8 / 27.9. Report it next to the verbatim WER as the number an app user showing fluent text would see; not CDLI-comparable.
- **KenLM word language models (6 Nov 2026, molab, `notebooks/molab_kenlm.py`):** KenLM is built from a pinned commit on molab (about 10 min, no GPU). `src/lm_corpus.py` makes the text (public Common Voice sentences, and the train transcripts; never dev, test or extra) and `src/build_lm.py` builds 3, 4 and 5-gram models for two corpora, `cv` (Common Voice only) and `mix` (Common Voice plus the train transcripts repeated 20 times), and compares them by perplexity on the cleaned dev transcripts. The 5-gram binaries `cv_5gram.bin` (77 MB) and `mix_5gram.bin` (79 MB) are in the **private** repo `oluwagbotty/kinyarwanda-ngram-lms` (the mix model holds train transcript n-grams). Perplexity of the CV 3-gram on dev: 2588 (1659 without OOVs); the other rows were not recorded (perplexity is a weak guide here, the decoding test decides).
- **KenLM decoding result (7 Nov 2026, molab, `notebooks/molab_lm_decode.py`, `src/lm_decode.py`): the best single model so far.** NeMo CTC (fine-tuned) + pyctcdecode + 5-gram, beam 100, alpha and beta chosen on the 238 dev picture-prompt clips only (both language models chose alpha 0.3, beta 0.0; dev picture WER 47.8 greedy, 43.0 cv, 42.3 mix), test scored once. Test, CDLI-style: **mix (Common Voice + train transcripts) 36.6 pooled / 36.9 per-utterance / CER 13.2**, cv (Common Voice only) 37.7 / 38.1 / 13.7, greedy 39.7 / 41.0 / 13.0. Against greedy (speakers resampled): mix -3.1 (interval -5.4 to -1.2), cv -2.0 (-4.3 to -0.2); 8 of 9 speakers better with mix. Picture prompts (plain normaliser, the honest open-vocabulary number): 43.6 to 40.3 (mix), 41.4 (cv); text prompts 36.2 to 31.2 (mix), 32.3 (cv). Substitutions drop (26.3 to 22.3% of words), insertions rise slightly (4.4 to 5.3). Against other systems (pooled, CDLI-style): NeMo + mix LM minus CDLI Whisper large -3.3 (-6.8 to +0.5), minus w2v-BERT -2.1 (-5.1 to +0.3), so on par or slightly better, at 120M parameters plus a 79 MB language model; per-utterance WER is clearly better than w2v-BERT (-3.7, -6.8 to -0.7), CER is 1.5 worse than w2v-BERT. Vote of NeMo+mix LM, w2v-BERT and Whisper large: 33.2. Decoding cost: 9 s (cv) and 64 s (mix) for 1,169 test clips with 16 processes on molab; single-core cost per clip not measured. The mix model holds n-grams of CDLI train transcripts, so it stays private; the cv model contains only Common Voice text (licence still to confirm). Caveats: alpha 0.3 / beta 0.0 sits at the edge of the grid (beta 0 was the lowest value), so a finer grid (alpha 0.15 to 0.45, beta -1 to 0.5) may gain a little. Without a language model pyctcdecode is 4.2 points worse than greedy on dev (it splits words at subword boundaries, 274 of 518 clips differ), so fixing that may also help. Files: `results/zero_shot/nemo-ctc-lr1e-4-lm-{cv,mix}.csv`, `results/lm_decode/`, `results/analysis/lm_*.csv`.
- **NeMo Conformer-CTC setup (5 Nov 2026, Colab):** `src/make_nemo_manifests.py`, `src/finetune_nemo.py`, `NemoCtc` in `src/models.py` and `notebooks/colab_nemo_ctc.ipynb`. NeMo installs on Colab's default Python 3.13. Zero-shot on 50 stratified test clips: WER 61.2, CER 23.6 (CDLI-style 59.6 / 23.1), against 47.4 / 16.0 for zero-shot w2v-BERT on the same sample. Fine-tuning gotcha: with small batches the batch-norm statistics of the Conformer get overwritten, and validation WER went from 0.76 (pretrained, 64 dev clips) to 1.50 in 16 steps. Keeping them fixed (`--freeze_bn`, now the default) gave 0.78, a lower learning rate alone made it worse (1.77). On a Colab T4 one epoch takes about 36 minutes. Kaggle with 2 GPUs (`--gpus 2`, DDP, `notebooks/kaggle_nemo_unattended.ipynb`): about 20 minutes per epoch, 119 minutes for 6 epochs. With `--gpus 2`, `--val_check_steps` counts batches per process, so use half the single-GPU value. molab: `notebooks/molab_nemo.py`, 22 minutes for 6 epochs. A larger Kinyarwanda NeMo model does not exist: the only sibling is `nvidia/stt_rw_conformer_transducer_large` (same 120M size, RNN-T loss, 16.2% against 18.2% WER on Common Voice for the CTC model). It is now fine-tuned (`--model_type rnnt` in `src/finetune_nemo.py`), see the RNN-T result above. The RNN-T loss needs `numba-cuda[cu13]` on molab (`src/check_rnnt_loss.py` checks it in seconds).

## 16. Clean-up and release plan (agreed 7 November 2026, not started)

Do this after the current experiments. Each step needs Emmanuel's go-ahead; steps 1 and 7 change public or shared state and cannot be undone easily.

1. **DONE (7 Nov 2026): commit history without the Claude co-author lines.** New head `d92ab03` (was `36a78f1`); all 67 commit trees, authors, dates and subjects unchanged, force-pushed with a lease. Old commit hashes quoted anywhere before this date no longer exist on GitHub. Original plan: All 41 commits on `feat/nemo-kaggle` (none on `main`) end with `Co-Authored-By: Claude ...`. Rewrite the messages (`git filter-repo --message-callback`, or `git filter-branch --msg-filter` that drops that line), check the diff of trees is empty, then force-push the branch. Nobody else should have the branch checked out at that moment. From now on no such lines (rule 8).
2. **One CPU benchmark method.** Today the cost table mixes the Mac M1 Pro (most rows) and molab (NeMo, NeMo + language model), different clip sets per language and different exports (PyTorch, ONNX, int8). Unify: one script (`src/cpu_benchmark.py`, extended for the language model beam search that `src/lm_cpu_benchmark.py` does now), one fixed clip set per language, the same thread counts (10 and 2, maybe 4), the same machine for every row, and the exact CPU recorded in each row. Then re-run every deployable model in one go. `cpu_name()` fails on molab: it reports "unknown". molab CPU, found on 7 Nov 2026 from `/proc/cpuinfo` and `lscpu`: Intel family 6 model 207 (**5th-gen Xeon Scalable, Emerald Rapids**, AVX-512 and AMX), 20 visible cores, gVisor sandbox, Supermicro SYS-521GE-TNRT. Record family and model number when the name is unknown. A server CPU is far faster than a budget device, so the Mac 2-thread rows (or a real low-cost laptop or phone) stay the closer guide.
3. **Unify the experiments.** One entry point per stage (zero-shot scoring, fine-tuning, language model decoding, comparison with bootstrap, CPU benchmark), each with `--language`; one results layout per language; one summary table with the same columns everywhere (pooled and per-utterance WER and CER, loops, prompt type, which normaliser). Move the background runner scripts used on molab (setup, sweep, fine-tune, language model) from the scratchpad into the repo (for example `scripts/molab/`), so every result can be re-run from the repo. Retire notebooks that the runners replace.
4. **Repo clean-up.** Remove or archive superseded scripts and notebooks (for example `analyze_ky_metadata.py` with the old repetition rule, `notebooks/molab_lm_decode_nemo.py` next to `molab_lm_decode.py`), untracked scratch folders (`results/compare/`, `results/finetune_smoke/`, `results/personalise/`), check `.gitignore`, and write a README that points to the wiki.
5. **Hugging Face clean-up.** List every `oluwagbotty/*` repo. Delete check and intermediate repos, give the rest consistent names, and add a **model card to every model**: base model and its licence, CDLI attribution statement and dataset link, training data and split (train only, dev for checkpoint choice), settings, test WER and CER (pooled and per-utterance, with speaker-bootstrap intervals), intended use, limits (9 test speakers, mostly young adult men, read and picture speech, indoor tablet audio), and no diagnosis claims.
6. **GitHub wiki (detailed).** The single reference for the unified experiments: data and splits, evaluation method and normalisers, every experiment with its exact command, machine, settings and results, the lessons and gotchas (sections 5, 6 and 15 of this file are the raw material), and how to reproduce each table.
7. **Make it public, within the CDLI terms.** Can be public: code, model weights with the attribution, the `cv` language models (Common Voice text, licence still to confirm), aggregate results. Decided 7 Nov 2026: keep the per-clip CSVs only locally (git-ignored) and remove them from the git history in a rewrite before the repo goes public. **History part DONE (7 Nov 2026):** all 9 GitHub branches (and the 16 local ones) rewritten with `git filter-branch --index-filter` to drop `results/zero_shot/`, `results/zero_shot_en/`, `results/phrase_match_*_{raw,fluent}.csv` and `results/variants/{variant,join}_pairs.csv` from every commit (81 paths; empty commits pruned), force-pushed with leases; every branch tip differs from before only by those files. Checked before: no secrets anywhere in the history, no audio, `.env` or `docs/` ever committed, and no 5-word sequence of any Kinyarwanda or English transcript in any version of the code, tests, notebooks, CLAUDE.md or README (the check found 12,596 in one per-clip CSV, so it works). No forks and no pull requests. Backup of the old history (with the transcripts): `data/backup/history-before-clean-2026-11-07.bundle` (git-ignored, local only). The files stay on disk and are git-ignored (`.gitignore`, with `results/finetune*/`, `results/personalise/` and `results/lm_decode_*/` per-clip files). GitHub may keep the old commits reachable by hash until its garbage collection; ask GitHub support to purge them before switching to public. **Still to do before public:** scripts and notebooks that read per-clip CSVs from the repo (`src/lm_decode_run.py` check 1, `notebooks/molab_lm_decode*.py` compare step, `src/phrase_match.py`, `src/rover.py`, `src/error_analysis.py`, `src/fluent_wer.py`, `src/variant_wer.py`, `src/compare_runs.py` usage) must fetch them from the private `oluwagbotty/zero-shot-results` when they are not on disk; the visibility switch waits for steps 2 to 6. **Must not be public:** the per-clip CSVs (they hold test transcripts; the dataset and transcripts must not be shared), the `mix` language models (n-grams of train transcripts), anything with audio. The per-clip CSVs are committed in the git history, so making the GitHub repo public needs a history rewrite that removes them (or a fresh public repo with clean history). Check the base model licences first (NeMo models CC-BY-4.0, Whisper Apache-2.0, CDLI models: check their cards).

