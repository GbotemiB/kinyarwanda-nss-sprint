# Speak Easy: Android app (offline)

Kotlin and Jetpack Compose app that runs the project's int8 ONNX speech models on the phone. No internet permission, no server:
the models ship inside the APK, and audio and text are never saved or sent.

Models (public on Hugging Face, `oluwagbotty`): Kinyarwanda `nemo-ctc-ky-ft-10ep-noise-onnx` (196 MB), English
`fastconformer-ctc-en-ft-10ep-noise-onnx` (184 MB). Both are `model.int8.onnx` plus `labels.json`.

## Build and run

1. Put the model files in `android/models/ky/` and `android/models/en/` (git-ignored, about 380 MB):
   `model.int8.onnx` and `labels.json` from each repo.
2. `local.properties` (git-ignored) must hold `sdk.dir=C:/Users/<you>/AppData/Local/Android/Sdk`.
3. `./gradlew assembleDebug`, then `adb install -r app/build/outputs/apk/debug/app-debug.apk`.
4. Tests: `./gradlew testDebugUnitTest` (text and decoding logic) and `./gradlew connectedDebugAndroidTest` (real models on a
   phone or emulator, compared with the Python reference in `tools/reference_decode.py`).

## How it maps to the laptop prototype

| Android | Python |
|---|---|
| `asr/Text.kt` | `src/scoring.py` normaliser, `src/phrase_match.py` fluent text |
| `asr/CtcDecoder.kt` | `app/engine.py` `words_with_confidence` |
| `asr/Recogniser.kt` | `src/models.py` `OnnxNemoCtc` (audio in, log probabilities out) |
| `asr/Phrases.kt` | `app/engine.py` `PhraseList` |
| `ui/` | `app/static/index.html` |

## Known limits

- No language model (the KenLM decoder is left out of version 1; about 2 to 3 WER points).
- Read aloud uses the phone's own voice. Most phones have none for Kinyarwanda, so those buttons stay hidden there.
- The APK is about 440 MB because it holds both models; fine for side-loading, too big for the Play Store as one file.
- Speed on a real phone is not measured yet. Emulator (x86 on a laptop): 0.8 s for a 5 s English clip.
