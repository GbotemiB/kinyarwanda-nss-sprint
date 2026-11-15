import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

import server


class FakeRecogniser:
    model_names = {"ky": "m-ky", "en": "m-en"}

    def __init__(self):
        self.calls = []

    def recognise(self, audio, sr, language, groups, k):
        self.calls.append((len(audio), sr, language, groups, k))
        return {"verbatim": "mu mu muhanda", "fluent": "mu muhanda", "words": [], "phrases": []}


class FakeSpeaker:
    def available(self, language):
        return language == "ky"

    def ready(self, language):
        return False

    def wav(self, text, language):
        return b"RIFFfake"


def _wav(seconds, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _client(groups=("everyday", "cdli")):
    rec = FakeRecogniser()
    return TestClient(server.create_app(rec, FakeSpeaker(), groups)), rec


def test_config_lists_languages_groups_and_voices():
    client, _ = _client()
    cfg = client.get("/api/config").json()
    assert set(cfg["languages"]) == {"ky", "en"} and cfg["groups"] == ["everyday", "cdli"]
    assert cfg["server_voice"] == {"ky": True, "en": False} and cfg["models"]["ky"] == "m-ky"
    assert cfg["voice_ready"] == {"ky": False, "en": False}


def test_recognise_reads_the_wav_and_passes_the_settings():
    client, rec = _client()
    r = client.post("/api/recognise?language=en&groups=everyday,cdli&k=50", content=_wav(1.0))
    assert r.status_code == 200 and r.json()["fluent"] == "mu muhanda"
    assert rec.calls == [(16000, 16000, "en", ["everyday", "cdli"], 10)]  # k is capped at 10


def test_recognise_rejects_bad_input_and_skips_very_short_recordings():
    client, rec = _client()
    assert client.post("/api/recognise?language=fr", content=_wav(1)).status_code == 400
    assert client.post("/api/recognise?groups=other", content=_wav(1)).status_code == 400
    assert client.post("/api/recognise", content=b"not audio").status_code == 400
    assert client.post("/api/recognise", content=_wav(0.1)).json()["note"] == "too short" and rec.calls == []


def test_speak_uses_the_server_voice_for_kinyarwanda_only():
    client, _ = _client()
    r = client.post("/api/speak?language=ky", content="Murakoze".encode())
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content == b"RIFFfake"
    assert client.post("/api/speak?language=en", content=b"Thank you").status_code == 404
    assert client.post("/api/speak?language=ky", content=b"  ").status_code == 400


def test_speaker_loads_each_voice_once_even_from_several_threads(monkeypatch):
    import threading
    import types

    loads = []

    class FakeVits:
        @staticmethod
        def from_pretrained(name):
            loads.append(name)
            return "model"

    class FakeTok:
        @staticmethod
        def from_pretrained(name):
            return "tokenizer"

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(VitsModel=FakeVits, AutoTokenizer=FakeTok))
    sp = server.Speaker()
    assert not sp.ready("ky")
    threads = [threading.Thread(target=sp.load, args=("ky",)) for _ in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert loads == ["facebook/mms-tts-kin"] and sp.ready("ky")


def test_config_hides_a_phrase_group_the_server_does_not_have():
    client, _ = _client(groups=["everyday"])
    assert client.get("/api/config").json()["groups"] == ["everyday"]


def test_recognise_refuses_a_phrase_group_the_server_does_not_have():
    client, rec = _client(groups=["everyday"])
    r = client.post("/api/recognise?language=ky&groups=everyday,cdli", content=_wav(1.0))
    assert r.status_code == 400 and rec.calls == []


def test_default_groups_come_from_the_phrase_files(monkeypatch):
    monkeypatch.setattr(server.engine, "available_groups", lambda: ["everyday"])
    client = TestClient(server.create_app(FakeRecogniser(), FakeSpeaker()))
    assert client.get("/api/config").json()["groups"] == ["everyday"]


def test_page_opens_on_free_speech_like_the_web_app():
    html = (Path(server.STATIC) / "index.html").read_text()
    assert 'const DEFAULTS = { language: "ky", start: "free",' in html
    assert 'data-tab="free" aria-selected="true"' in html and '<section id="phrase" hidden>' in html
    web = (Path(server.STATIC).parent.parent / "web" / "app.js").read_text()
    assert 'start: "free"' in web
