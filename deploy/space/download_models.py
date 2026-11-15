# Run once at image build time: downloads the app's two int8 ONNX models (public Hub repos) and the MMS Kinyarwanda voice
# into the Hugging Face cache, and checks that each one loads.
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))

import engine  # noqa: E402
import server  # noqa: E402

for language, name in engine.DEFAULT_MODELS.items():
    engine.models.load_model(name, num_threads=1, device="cpu")
    print(f"loaded {language}: {name}")
speaker = server.Speaker()
for language in server.TTS_MODELS:
    speaker.load(language)
    print(f"loaded voice {language}: {server.TTS_MODELS[language]}")
print("phrase groups on this server:", engine.available_groups())
