# Android app plan (draft, 12 November 2026)

A plan, not a commitment. The laptop prototype in `app/` stays the fallback for the 21 November testing day.

## 1. Who it is for

| User | What they do in the app |
|---|---|
| Person who stutters | Speak; see their words on screen (phrase mode or free mode); choose a phrase to show large or read aloud |
| Speech therapist | See how a person's speech changes between sessions; record sessions with the person's consent |
| Research team | With consent only: collect new recordings and corrected transcripts to train better models |

## 2. What the app must never do

- **No diagnosis.** The app never says a person "has" a condition or "is" mild, moderate or severe (project rule 7). It shows measures, and the therapist makes the judgement.
- Never speak for the person: suggestions appear on screen and the person chooses.
- Never stop listening on silence (tap to start, tap to finish).
- No audio leaves the phone unless the person has agreed to share it for that recording.
- No error wording; show progress positively (design rules, CLAUDE.md section 8).

## 3. Technical base (already built)

- Model: noise-trained Conformer-CTC, int8 ONNX, 196 MB (`oluwagbotty/nemo-ctc-ky-ft-10ep-noise-onnx`, `model.int8.onnx`). The graph goes from raw 16 kHz audio to log probabilities, so the phone needs only `onnxruntime-android`. English: the FastConformer int8 ONNX, 184 MB.
- Speed on a laptop: 0.42 to 0.55 s per clip on 2 to 8 threads. Phone speed is not measured yet; that is the first thing to check.
- Decoding: greedy CTC in Kotlin (a few lines). The KenLM language model is left out of version 1: about 1.5 to 3 points better WER, but it needs a native decoder on Android.
- Phrase matching: edit distance against the phrase list, as in `app/engine.py`.
- Read aloud: Android has no Kinyarwanda voice. MMS-TTS (`facebook/mms-tts-kin`) is CC BY-NC (non-commercial) and large. Options: record a human voice for the phrase list (small and natural), or keep MMS for a free research version only.

## 4. Features by stage

### Stage A: person mode (first)
1. Record (tap to start, tap to finish), recognise on the phone, show the text.
2. Phrase mode: closest phrases from a list, the person taps one, it shows large or is read aloud.
3. Free mode: the text with low-confidence words shown lighter.
4. Settings: phrase or free mode, text size, phrase list.

### Stage B: therapist view
Measures per session, computed on the phone from the audio and the recognised text:
- **Speaking rate** (words per second after removing silence). In the CDLI data the median rate goes with severity (typical 0.91, mild 0.71, moderate 0.50, severe 0.45 words per second), so it is a useful measure to track over time.
- **Repetitions** per 100 words, from the transcript with the stoplist rule (CLAUDE.md section 4).
- **Pauses**: the number and length of silent gaps (blocks are not visible in text).
- A chart of these across sessions, for the therapist to interpret. No labels such as "severe".

Each measure must be checked against the therapists' own judgement before anyone relies on it.

### Stage C: data collection (opt-in)
Why: the learning curve showed about 3 WER points gained per doubling of stuttered training speech, still not flattening. New data is the most direct way to improve the model.
- The person (or the therapist) corrects the transcript after a recording. The corrected text is the training label.
- Each recording stores: audio, corrected transcript, prompt type (read sentence or free speech), and only the metadata the person agrees to (age range, gender, therapist-given severity if any). No name or phone number in the data.
- Stored encrypted on the phone and uploaded only to a server the project controls, only after consent for that recording.
- Needed first: a consent form and an ethics approval (CMU-Africa review board, and the Rwanda National Ethics Committee for research with people), compliance with Rwanda's personal data protection law (Law No. 058/2021), and a plan for who can access the data. Consent must cover what the data is used for (model training, research) and allow withdrawal.
- The CDLI data cannot be used commercially, so data collected this way could also become the base for a licensed product, if the consent allows it.

### Stage D: severity research (not in the app until it is validated)
Idea: a model that estimates a severity level from a recording, to help a therapist see changes.
- Labels in the CDLI data are per speaker (Mild 22, Moderate 25, Severe 11 speakers; 3 typical). That is about 60 speakers, and the test split has only 3 per level, so any accuracy number would be very uncertain. Evaluation must use speaker-level cross-validation (no speaker in both training and evaluation).
- Simple features first: speaking rate, repetition rate, pause statistics, and the recogniser's confidence. Then compare with an audio classifier on the encoder features.
- The output is a support for the therapist, never a diagnosis shown to the person, and is not released before therapists have checked it on new people.
- The CDLI terms forbid re-identifying speakers; a severity model must not be used to do that.

## 5. Milestones

| # | Milestone | Check |
|---|---|---|
| 1 | Android project loads the int8 ONNX model and transcribes a WAV file | Same text as `app/engine.py` on 20 test clips; time per clip on 2 to 3 real phones, including one low-cost phone |
| 2 | Recording and phrase mode | One person completes 10 phrases |
| 3 | Free mode and settings | |
| 4 | Therapist view (on the phone only, no upload) | A therapist reviews the measures on their own sessions |
| 5 | Data collection with consent and upload | Ethics approval in place first |
| 6 | Severity research on the CDLI data (offline experiment) | Speaker-level cross-validation results with intervals |

## 6. Open questions

1. Kotlin with onnxruntime-android, or a cross-platform framework (Flutter, React Native)? Kotlin is the simplest for on-device audio and ONNX.
2. The lowest phone the app must run on (RAM, Android version). 196 MB of weights plus about 1 GB peak RAM on a laptop; to be measured on phones.
3. Who hosts the collected data, and under which agreement.
4. Which therapists will check the measures, and how many.
5. Read-aloud voice: recorded human voice or a TTS model with a suitable licence.
