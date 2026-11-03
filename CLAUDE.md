# CLAUDE.md — Kinyarwanda Stuttering ASR (Rwanda Innovation Sprint)

This file gives Claude Code the full project context. Read it at the start of every session.
Last updated: 24 October 2026 (before switching to Claude Code).

---

## 0. Rules for Claude Code (read first)

1. **Never make git commits or push.** Make the file changes and leave committing to Emmanuel.
2. **Small, working, iterative steps.** Test on a small sample (20–50 clips) before any full run. Give concise, direct fixes when debugging.
3. **Simple, basic English** in all writing and comments. Spell out acronyms the first time. No exaggeration.
4. **Never commit or print** audio, Hugging Face tokens or the CDLI API key. Keep secrets in a git-ignored `.env`.
5. **No speaker overlap** between training and evaluation. **Never train on `extra`** when reporting `test` or `dev` results.
6. **Never try to re-identify speakers** (CDLI Terms & Conditions).
7. **No diagnosis claims** anywhere (code, docs, app text).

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
| **Google Colab (free T4, 16 GB)** | Whisper large-v3 runs; fine-tuning models of 300M+ parameters | Claude Code cannot drive Colab directly. Workflow: Claude Code writes and tests scripts on the Mac → Emmanuel commits and pushes → clone and run in Colab → bring results CSV back. Save results and HF cache to Google Drive (sessions disconnect). Kaggle notebooks are a similar free option. |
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
- `ky_nss` = `cdli/whisper-large-v3_finetuned_kinyarwanda_nonstandard_speech_v1.0` (CDLI reports 57% → 38% WER).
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
| 5 | **Whisper small**, CDLI two-stage recipe | ~0.2B | Yes | Stage 1 typical Kinyarwanda, stage 2 stuttered speech (encoder + output layer, decoder frozen, SpecAugment) |
| 6 | Simba-S (UBC-NLP, EMNLP 2025), MMS-1B-all | varies | check | Multilingual African; quick zero-shot only |
| ref | Sunbird Whisper large-v3 Kinyarwanda (1st place Kaggle Tracks B & C) | 1.5B | Yes | Strong comparison; too big to deploy |
| ref | mbazaNLP Coqui STT (`mbazaNLP/kinyarwanda-coqui-stt-model`) | tiny | No | 2022 TF Lite; "smallest possible" reference |

Skip: Omnilingual ASR LLM variants (add a 1.2B decoder; can loop); English-only leaders (Canary-Qwen, Parakeet) — no Kinyarwanda.

Kinyarwanda Whisper models (#4, ref) can replace stage 1 of the CDLI recipe: fine-tune directly on stuttered data.

Model-card error rates are on typical speech, not stuttering — our zero-shot test decides.

### Evaluation method (match CDLI)
- Test split; greedy decoding (`num_beams=1`, `do_sample=False`); Whisper `BasicTextNormalizer` for every model.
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
5. **Could not match CDLI's 38%.** Likely: different metric (check model card / per-speaker table), fp16 and batching (test fp32, batch 1 on the 17 loop clips + 100 random), or different model version (send the 17 loop clips through the hosted API). Ruled out: language, normaliser, 30 s rule, token limit. Ask Katrin; send our per-speaker table.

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
- **To check:** CDLI data licence for commercial use; NeMo model licence.

## 10. Research plan

Done: data analysis; `ky_nss` baseline.

Next (in order):
1. **Zero-shot comparison script** for all candidate models (section 5), same scoring; 20 clips per model on the Mac first, then the full test set (small models on the laptop GPU, large ones in Colab).
2. Re-run the baseline with the loop fix; diagnose the 38% gap.
3. **CPU speed tests** on the Mac (full threads and limited threads) for every model, including int8 versions.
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
- Large Whisper models (`whisper-ky-leophill`, `whisper-ky-cdli`): to be run on Colab.
- These are 3-clip smoke tests, not WER results.
- Zero-shot comparison: `src/zero_shot.py <model> --n 50` (sample of the test split stratified by speaker and prompt type with a fixed seed, resumable, writes `results/zero_shot/<model>.csv` and `results/zero_shot_summary.csv`). Scoring is in `src/scoring.py`, clip reading in `src/data.py`. `src/config.py` detects Colab, Kaggle or local and picks the results folder and secret source. Notebook: `notebooks/colab_kaggle_zero_shot.ipynb`.
- **Sampling note (2 Nov 2026):** the first version of `--n 50` took the first rows per speaker, which are all text prompts. The 50-clip numbers from that version (`omni-300m-int8` 78.8% WER, `w2vbert-ky` 52.0%, `w2vbert-ky-qint8` 52.0%) are text prompts only and are not comparable to full-set numbers. The sampling is now stratified by speaker and prompt type. Those three 50-clip runs still need to be redone with the new sample.
- Full test set, `w2vbert-ky` (PyTorch fp32, Mac GPU, zero-shot): WER 49.7%, CER 15.2%, per-utterance WER 53.8%, 0 loops, 1,169 clips.
- Phrase matching (`src/phrase_match.py`, text prompts only, bank from train): `w2vbert-ky` top-1 95.3% and top-5 97.4% on 340 test clips; WER against the fluent reference 53.0% before and 31.6% after snapping to the phrase.
