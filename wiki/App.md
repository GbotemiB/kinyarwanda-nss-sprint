# Laptop app

The first prototype: a local Python server and one page, kept as the fallback for the testing day (21 November 2026).
The installable, offline version that runs on phones is the [web app](Web-App.md); it has the same screens and the same models.

## Run it

```
pixi run python app/server.py        # then open http://localhost:8000 in Chrome or Safari
```

The server listens on localhost only and works offline once the models and voice are downloaded. Options: `--ky_model`, `--en_model`
(registry names), `--threads`, `--port`, `--host` (default `127.0.0.1`). On a machine without the private CDLI phrase files
(`data/phrases/`), the server offers only the everyday phrases.

## Design rules (from people who stutter)

- **Do not cut people off on silence:** tap to start, tap when done; a 2-minute safety limit only.
- **The person chooses:** the app suggests phrases; nothing is spoken unless the person taps.
- **Discreet:** calm colours, no red, no "error" wording, text on screen by default.
- **Autocorrect without guessing:** the fluent view removes repetitions only; words the model is unsure of are shown lighter.
- **Settings by need:** how close a phrase match must be, text size, read aloud on or off.

## Screens

- **Phrases:** say a phrase; up to 3 closest phrases appear as large cards with their meaning and a **Hear it** button. Choosing one shows
  it in large text with **Speak it**. If nothing is close enough (default 45% similarity), the page suggests trying again or free speech.
- **Free speech:** the transcript with repetitions removed (or every word), unsure words lighter, **Edit**, **Speak it**.
- **Settings:** language, start screen (Free speech by default, as in the web app), phrase lists, match threshold, text size, read aloud, hide repeated words.

## How it works

| Part | File | Detail |
|---|---|---|
| Recording | `app/static/index.html` | Browser microphone, converted to 16 kHz 16-bit WAV in the page |
| Recognition | `app/engine.py` | One int8 ONNX model per language, greedy decoding with a confidence per word (lowest token probability) |
| Fluent text | `src/phrase_match.py` | Removes written repetitions, with the stoplist of short real words |
| Phrase matching | `app/engine.py` | Edit-distance similarity after removing repetitions |
| Read aloud | `app/server.py` | Kinyarwanda: `facebook/mms-tts-kin`, loaded in the background at start. English: the browser's own voice. |
| Privacy | | Audio and text exist only for the request; nothing is saved |

## Phrase lists (`src/build_phrases.py`)

- **Everyday:** 111 Kinyarwanda and 110 English phrases from the Wikivoyage Kinyarwanda phrasebook (CC BY-SA), topics Basics, Problems,
  Directions, Shopping, Eating, Money, Taxi and Bus. Tourist sections, slash alternatives and fill-in blanks are left out. Not checked by a
  Kinyarwanda speaker; known errors include "folomage" given as butter (it is cheese). In `app/phrases/`.
- **CDLI read sentences:** the 200 sentences of the train split per language, for comparison with test numbers. They are dataset
  transcripts, so they are written to `data/phrases/` (git-ignored) on each machine.
- Look-alike pairs the app may confuse are printed by the script (for example `amagi`/`amazi`, eggs and water); the meaning is shown on each card.

## Voice decision (8 November 2026)

Compared: AfriSpeech `africa-tts` English in its Kinyarwanda voice and its default English voice, the Mac's South African English voice, and
`africa-tts` against MMS for Kinyarwanda. Kept MMS for Kinyarwanda and the browser voice for English, to keep the app small; the
Rwandan-sounding English was not convincing. Sema TTS (Apache 2.0) did not load on the Mac CPU in 21 minutes. MMS is non-commercial
(CC BY-NC): test day only, to be replaced before any product.

## Limits

Interface labels are English only. Phrase mode accuracy is measured on CDLI read sentences, not on the everyday list. See
[Lessons and limits](Lessons-and-Limits.md).
