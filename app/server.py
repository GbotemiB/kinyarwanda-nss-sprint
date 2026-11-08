# The laptop app: a small local web server and one page (app/static/index.html). Runs offline once the models are downloaded.
# The page records in the browser, converts to 16 kHz WAV and posts it here; nothing is saved on disk.
# Text-to-speech: Kinyarwanda uses Meta's MMS voice (facebook/mms-tts-kin, CC BY-NC 4.0: non-commercial, fine for the test day, to be
# replaced before any product); English uses the browser's own voice, so /api/speak answers 404 for English.
# Usage: pixi run python app/server.py [--port 8000] [--threads 4] [--ky_model nemo-ky-10ep-noise-int8] [--en_model ...]
#        then open http://localhost:8000 (the microphone works on localhost without HTTPS)
import argparse
import io
import threading
from pathlib import Path

import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response

import engine

STATIC = Path(__file__).resolve().parent / "static"
TTS_MODELS = {"ky": "facebook/mms-tts-kin"}
LANGUAGES = {"ky": "Ikinyarwanda", "en": "English"}
GROUPS = ("everyday", "cdli")


class Speaker:
    """Text-to-speech, one model per language, loaded on first use."""

    def __init__(self):
        self._voices, self._lock = {}, threading.Lock()

    def available(self, language):
        return language in TTS_MODELS

    def ready(self, language):
        return language in self._voices

    def load(self, language):
        """Load the voice once (the first load downloads it, about a minute). Safe to call from several threads."""
        from transformers import AutoTokenizer, VitsModel

        with self._lock:
            if language not in self._voices:
                self._voices[language] = (VitsModel.from_pretrained(TTS_MODELS[language]), AutoTokenizer.from_pretrained(TTS_MODELS[language]))
        return self._voices[language]

    def warm_up(self):
        """Load every server voice in a background thread, so the first "Speak it" does not wait for the download."""
        threading.Thread(target=lambda: [self.load(lang) for lang in TTS_MODELS], daemon=True).start()

    def wav(self, text, language):
        import torch

        model, tokenizer = self.load(language)
        with torch.no_grad():
            audio = model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()
        buf = io.BytesIO()
        sf.write(buf, audio, model.config.sampling_rate, format="WAV")
        return buf.getvalue()


def create_app(recogniser=None, speaker=None):
    app = FastAPI(title="Kinyarwanda speech app (prototype)")
    recogniser = recogniser or engine.Engine()
    speaker = speaker or Speaker()

    def check_language(language):
        if language not in LANGUAGES:
            raise HTTPException(400, f"language must be one of {sorted(LANGUAGES)}")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config_info():
        return {"languages": LANGUAGES, "groups": list(GROUPS), "server_voice": {lang: speaker.available(lang) for lang in LANGUAGES},
                "voice_ready": {lang: speaker.ready(lang) for lang in LANGUAGES},
                "models": recogniser.model_names}

    @app.post("/api/recognise")
    async def recognise(request: Request, language: str = "ky", groups: str = "everyday", k: int = 3):
        check_language(language)
        chosen = [g for g in groups.split(",") if g]
        if not chosen or any(g not in GROUPS for g in chosen):
            raise HTTPException(400, f"groups must be a comma-separated subset of {list(GROUPS)}")
        body = await request.body()
        try:
            audio, sr = sf.read(io.BytesIO(body), dtype="float32")
        except Exception as error:  # not a readable WAV file
            raise HTTPException(400, f"could not read the audio: {error}") from error
        if len(audio) < sr * 0.2:
            return {"verbatim": "", "fluent": "", "words": [], "phrases": [], "note": "too short"}
        return recogniser.recognise(audio, sr, language, chosen, max(1, min(k, 10)))

    @app.post("/api/speak")
    async def speak(request: Request, language: str = "ky"):
        check_language(language)
        if not speaker.available(language):
            raise HTTPException(404, "no server voice for this language: the page uses the browser's voice")
        text = (await request.body()).decode("utf-8").strip()
        if not text or len(text) > 300:
            raise HTTPException(400, "text must be 1 to 300 characters")
        return Response(speaker.wav(text, language), media_type="audio/wav")

    return app


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ky_model", default=engine.DEFAULT_MODELS["ky"])
    ap.add_argument("--en_model", default=engine.DEFAULT_MODELS["en"])
    a = ap.parse_args()
    voices = Speaker()
    voices.warm_up()
    app = create_app(engine.Engine({"ky": a.ky_model, "en": a.en_model}, a.threads), voices)
    uvicorn.run(app, host="127.0.0.1", port=a.port)  # localhost only: the laptop is the device
