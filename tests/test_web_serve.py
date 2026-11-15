import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

import serve


def _handler(clips, isolate=False):
    h = serve.Handler.__new__(serve.Handler)  # no socket: only the path and header logic is tested
    h.clips, h.isolate, h.directory = clips, isolate, str(serve.WEB)
    return h


def test_clips_are_served_from_the_clips_folder_only(tmp_path):
    h = _handler(tmp_path)
    assert h.translate_path("/clips/clip_000.wav") == str(tmp_path / "clip_000.wav")
    assert h.translate_path("/clips/../../.env") == str(tmp_path / ".env")  # file name only: cannot leave the folder


def test_other_paths_come_from_web(tmp_path):
    h = _handler(tmp_path)
    assert h.translate_path("/spike/index.html") == str(serve.WEB / "spike" / "index.html")


def test_without_clips_folder_clips_are_not_special():
    h = _handler(None)
    assert h.translate_path("/clips/x.wav") == str(serve.WEB / "clips" / "x.wav")


def test_isolate_adds_the_two_headers(monkeypatch):
    sent = []
    h = _handler(None, isolate=True)
    h.send_header = lambda k, v: sent.append((k, v))
    monkeypatch.setattr(serve.http.server.SimpleHTTPRequestHandler, "end_headers", lambda self: None)
    h.end_headers()
    assert ("Cross-Origin-Opener-Policy", "same-origin") in sent
    assert ("Cross-Origin-Embedder-Policy", "credentialless") in sent
