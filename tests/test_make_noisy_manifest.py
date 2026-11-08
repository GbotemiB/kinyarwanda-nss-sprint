import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import make_noisy_manifest as mnm
import noise_eval


def _rows(n):
    return [{"audio_filepath": f"/x/clip{i}.wav", "duration": 1.0, "text": "a", "speaker_id": f"S{i % 3}"} for i in range(n)]


def test_plan_noises_about_the_asked_share_with_snrs_in_range_and_is_stable():
    rows = _rows(2000)
    p = mnm.plan(rows, 0.5, 0, 20)
    noisy = [c for c in p if c is not None]
    assert 0.45 < len(noisy) / len(rows) < 0.55
    assert all(k in mnm.KINDS and 0 <= snr <= 20 for k, snr in noisy)
    assert {k for k, _ in noisy} == set(mnm.KINDS)
    assert p == mnm.plan(rows, 0.5, 0, 20) and p[:10] == mnm.plan(rows[:10], 0.5, 0, 20)  # same per clip, whatever the row order
    assert all(c is None for c in mnm.plan(rows, 0.0, 0, 20)) and all(c is not None for c in mnm.plan(rows, 1.0, 0, 20))


def test_training_noise_never_uses_the_test_environments():
    assert not set(mnm.TRAIN_DEMAND) & set(noise_eval.DEMAND) and not set(mnm.TRAIN_DEMAND.values()) & {"PCAFETER", "STRAFFIC"}


def test_speaker_of_falls_back_to_the_file():
    assert mnm.speaker_of({"audio_filepath": "a.wav", "speaker_id": "RW1"}) == "RW1"
    assert mnm.speaker_of({"audio_filepath": "a.wav"}) == "a.wav"


def test_end_to_end_writes_noisy_copies_and_keeps_validation(tmp_path, monkeypatch):
    src = tmp_path / "nemo"
    (src / "wavs").mkdir(parents=True)
    rows = []
    for i in range(40):
        wav = src / "wavs" / f"c{i}.wav"
        sf.write(str(wav), (0.1 * np.sin(np.linspace(0, 300 + i, 16000))).astype(np.float32), 16000)
        rows.append({"audio_filepath": str(wav), "duration": 1.0, "text": f"t{i}", "speaker_id": f"S{i % 4}"})
    (src / "train.json").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (src / "validation.json").write_text(json.dumps(rows[0]) + "\n")
    monkeypatch.setattr(mnm, "load_train_demand", lambda kinds: {k: np.random.default_rng(1).standard_normal(48000).astype(np.float32)
                                                                  for k in mnm.TRAIN_DEMAND})
    out = tmp_path / "noisy"
    monkeypatch.setattr(sys, "argv", ["x", "--manifests", str(src), "--out", str(out), "--babble_pool", "20"])
    mnm.main()
    lines = [json.loads(l) for l in (out / "train.json").read_text().splitlines()]
    assert [l["text"] for l in lines] == [r["text"] for r in rows]  # same clips, same order, same targets
    noisy = [l for l in lines if "noise" in l]
    assert 10 < len(noisy) < 30
    for l in noisy:
        assert l["audio_filepath"].startswith(str(out)) and Path(l["audio_filepath"]).exists()
        clean = sf.read(str(src / "wavs" / Path(l["audio_filepath"]).name))[0]
        assert not np.allclose(sf.read(l["audio_filepath"])[0], clean, atol=1e-3)
    assert all(l["audio_filepath"].startswith(str(src)) for l in lines if "noise" not in l)
    assert (out / "validation.json").read_text() == (src / "validation.json").read_text()
