# Web app (installable, offline)

Speak Easy as a website that installs to the phone's home screen (a PWA, progressive web app) and then works without internet.
The speech model runs **on the phone, in the browser**: no server does any recognition, and audio never leaves the device.

Live: **https://speak-easy-amber.vercel.app** (Vercel Hobby plan, non-commercial). Code: `web/`.

## What a person sees

- First visit: an **install banner** at the top (Android: an Install button; iPhone: "tap Share, then Add to Home Screen"; "Not now" hides
  it for 3 days; never shown inside the installed app). Settings also has an install section.
- A panel asks to **download the speech model once** for the chosen language (Kinyarwanda 196 MB, English 184 MB, Wi-Fi recommended),
  with a progress bar. The record buttons stay off until the model is ready.
- Then the same screens as the [laptop app](App.md): **Free speech** (the default start screen), **Phrases**, **Settings**. Tap to start,
  tap when done, never stops on silence.
- Settings lists the models on the device (download or remove per language) and the space the app uses.
- Read aloud uses the browser's own voices only. Most devices have no Kinyarwanda voice, so the Speak buttons are hidden for Kinyarwanda
  and Settings says so.

## How it works

| Part | File | Detail |
|---|---|---|
| Page | `web/index.html`, `web/app.js` | Screens, recording (raw microphone samples through `AudioContext`, resampled to 16 kHz in JavaScript), install banner |
| Model worker | `web/lib/asr-worker.js` | Downloads, checks, saves, prepares and runs the model off the main thread, so the page never freezes |
| Text logic | `web/lib/engine.js` | JavaScript port of the Python engine: Whisper normaliser, written-repetition removal (`fluent`, with the stoplist), greedy CTC with a confidence per word, phrase matching (Levenshtein similarity, same tie order as Python) |
| Models | `web/lib/models.js` | The two int8 ONNX app models (`nemo-ky-10ep-noise-int8`, `fastconformer-en-10ep-noise-int8`), downloaded from their public Hugging Face repos, **pinned to a commit** so a new upload cannot change the app silently; file sizes are checked so a cut-off download never counts as saved |
| Runtime | `onnxruntime-web` 1.31.1 (WebAssembly), served by the app itself | Up to 4 threads when the page is cross-origin isolated, otherwise 1 |
| Offline | `web/sw.js` | Service worker keeps the app's 17 files (network first, saved copy when offline or after 4 s). It never touches the model cache, so an app update never forces a new model download |
| Install | `web/manifest.webmanifest`, `web/icons/` (drawn by `make_icons.py`) | Standalone app, maskable icon |
| Phrases | `web/data/phrases-{ky,en}.json` (`web/build_phrases.py`) | The everyday lists only; the CDLI read sentences are dataset transcripts and are never in the web app |

## Results

- **Same output as Python.** The Kinyarwanda int8 model in the browser gives the Python greedy text on 19 of 20 sample clips (the other
  differs by one near-tie token, as in the native ONNX check), and the full app output (verbatim, fluent, words, phrase suggestions)
  matches the Python app engine on the same 19. The JavaScript text logic matches Python on 407 texts, 36 synthetic decodes and 318 phrase
  queries (`tests/web/`).
- **Speed** (Kinyarwanda int8 model):

| Device | Threads | Speed | Model preparation (each app start) |
|---|---|---|---|
| Android phone, Chrome 157 | 4 | 4.1 s of speech in 0.54 s (real-time factor 0.13) | 15.1 s |
| Mac M1 Pro, Chrome | 4 | 1.05 s per 15 s clip (real-time factor 0.07) | 0.7 s |
| Mac M1 Pro, Chrome | 1 | 3.66 s per 15 s clip (real-time factor 0.25) | |
| Mac M1 Pro, Python onnxruntime (reference) | 1 | 1.26 s per 15 s clip | |

  The browser runs about 3 times slower than native code on one thread, but even one thread is 4 times faster than real time on the Mac.
  The phone's model preparation (15 s) is the slowest part; it happens once per app start, while a "Getting ready" message shows.
- **Offline check** (headless Chrome against the live site, all network blocked by a dead proxy): the installed app opens, the model is
  ready, the page is still cross-origin isolated, and recognition works.
- **Not tested yet:** iPhone (Safari). It will probably run on one thread.

## Build, run and deploy

```
cd web
npm ci && npm run build                      # onnxruntime files into vendor/ort/, the published files into dist/ (allow list in build.mjs)
python serve.py --isolate --root dist        # local test at http://localhost:8090/index.html, exactly as published
npx vercel deploy --prod                     # publish (the project is linked to web/)
```

- `web/vercel.json` builds with `npm ci && npm run build`, publishes `dist/` only (no spike page, Python or `node_modules`), and sends the
  headers the app needs: `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` (threads),
  `Permissions-Policy: microphone=(self)`, and no caching for `sw.js` (so updates reach phones).
- Pushes to `main` deploy automatically once the Vercel GitHub app has access to the private repo and the project's Root Directory is `web`.
  On the Hobby plan, private-repo commits only deploy when the commit author is the Vercel account owner.
- `web/spike/` is the milestone 1 test page (one model, timings table, errors shown on the page), kept for checking new phones:
  `python web/serve.py --isolate` then `/spike/?threads=4`.

## Tests

`node --test tests/web/*.test.mjs` (also run by `pixi run test` through `tests/test_web_engine.py`):

| File | Checks |
|---|---|
| `engine.test.mjs` | JavaScript text logic against Python outputs in `tests/fixtures/web_engine_cases.json` (re-make with `tests/web/make_engine_fixtures.py`) |
| `models.test.mjs` | Pinned revisions, known sizes, no `/api/` calls and no CDLI phrase files in the web app |
| `pwa.test.mjs` | Manifest and icon sizes, service worker file list, models never deleted on update, install banner, free speech default |
| `build.test.mjs` | Only app files published, everything offline-critical published, Vercel headers, pinned onnxruntime-web |

## Decisions and gotchas

- **Why not a server:** Hugging Face Docker Spaces need a PRO subscription since late 2026 (even on free CPU); free hosts have too little
  memory (the server app uses about 1.4 GB). In the browser the phone does the work, so static hosting is enough and audio stays private.
- **Threads and the model download:** threads need cross-origin isolation (COOP + COEP). With `COEP: require-corp` the browser blocks the
  model from Hugging Face (its CDN sends CORS but no `Cross-Origin-Resource-Policy` header); `COEP: credentialless` allows it.
- **The STFT front end works in onnxruntime-web:** the exported graph (opset 18, raw audio in) runs unchanged; no JavaScript feature code.
- **Recording:** the first test page used `MediaRecorder` + `decodeAudioData`, which failed silently on a phone. Raw samples through
  `AudioContext` (as the laptop app does) work everywhere tested.
- **Output copy:** the worker copies the model output before sending it to the page, because onnxruntime may return a view of shared memory.
- **Service worker cache names:** the app's files use `speak-easy-shell-*` and are replaced on update; models use `speak-easy-models-v1`.
  Never clear every cache on update (a common PWA pattern), or phones re-download 196 MB.
- **Free test tunnels:** `cloudflared tunnel --url http://localhost:<port>` gives a temporary HTTPS link (the microphone needs HTTPS). The
  laptop must stay on; the link changes on each start. The live site replaces this.
