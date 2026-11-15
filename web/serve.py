# A small static server for the browser app in web/, for testing on this laptop (Vercel serves it in production).
# --isolate adds the two headers that let the page use several threads (cross-origin isolation). COEP "credentialless" still
# allows the model download from Hugging Face, which does not send a Cross-Origin-Resource-Policy header.
# --clips DIR serves local test WAV files under /clips/ (never put audio inside web/).
# --root dist serves the built app exactly as Vercel publishes it (run `npm ci && npm run build` in web/ first).
# Usage: python web/serve.py [--port 8090] [--isolate] [--clips data/sample/ky] [--root dist]
#        then open http://localhost:8090/index.html (the app) or /spike/ (the model test page)
import argparse
import functools
import http.server
from pathlib import Path

WEB = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".webmanifest": "application/manifest+json",
                      ".mjs": "text/javascript", ".wasm": "application/wasm"}
    isolate = False
    clips = None

    def translate_path(self, path):
        if self.clips and path.split("?")[0].startswith("/clips/"):
            name = Path(path.split("?")[0]).name  # file name only: no way out of the clips folder
            return str(self.clips / name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        if self.isolate:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        super().end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--isolate", action="store_true")
    ap.add_argument("--clips", type=Path)
    ap.add_argument("--root", default=".", help="folder inside web/ to serve, e.g. dist")
    a = ap.parse_args()
    Handler.isolate, Handler.clips = a.isolate, (a.clips.resolve() if a.clips else None)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=str(WEB / a.root)))
    print(f"serving {WEB / a.root} on http://localhost:{a.port}/spike/ (isolate={a.isolate}, clips={Handler.clips})")
    server.serve_forever()
