import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import make_sample as ms


def test_to_mono_keeps_1d_audio():
    a = np.array([0.1, 0.2, 0.3])
    out = ms.to_mono(a)
    assert out.dtype == np.float32
    assert out.shape == (3,)


def test_to_mono_averages_channels_first():
    a = np.stack([np.ones(100), np.zeros(100)])  # (channels, samples)
    out = ms.to_mono(a)
    assert out.shape == (100,)
    assert np.allclose(out, 0.5)


def test_to_mono_averages_channels_last():
    a = np.stack([np.ones(100), np.zeros(100)], axis=1)  # (samples, channels)
    out = ms.to_mono(a)
    assert out.shape == (100,)
    assert np.allclose(out, 0.5)


def test_build_row_strips_speaker_id_and_maps_columns():
    ex = {"audio_id": "a1", "speaker_id": "RW002 ", "prompt_type": "picture",
          "audio_length": 3.2, "transcription": "mu mu mwaka"}
    row = ms.build_row(ex, "clip_000.wav")
    assert row == {"audio_id": "a1", "file": "clip_000.wav", "speaker_id": "RW002",
                   "prompt_type": "picture", "audio_length": 3.2, "reference": "mu mu mwaka"}


def test_build_row_fails_on_missing_key():
    with pytest.raises(KeyError):
        ms.build_row({"audio_id": "a1"}, "clip_000.wav")


def _write_sample(tmp_path, sr=16000, channels=1, reference="mwaramutse"):
    shape = (sr,) if channels == 1 else (sr, channels)
    sf.write(tmp_path / "clip_000.wav", np.zeros(shape, dtype=np.float32), sr)
    pd.DataFrame([{"audio_id": "a1", "file": "clip_000.wav", "speaker_id": "RW002",
                   "prompt_type": "picture", "audio_length": 1.0,
                   "reference": reference}]).to_csv(tmp_path / "sample.csv", index=False)


def test_validate_sample_accepts_good_sample(tmp_path):
    _write_sample(tmp_path)
    assert ms.validate_sample(tmp_path) == []


def test_validate_sample_flags_wrong_sample_rate(tmp_path):
    _write_sample(tmp_path, sr=8000)
    assert any("sample rate" in p for p in ms.validate_sample(tmp_path))


def test_validate_sample_flags_stereo(tmp_path):
    _write_sample(tmp_path, channels=2)
    assert any("channels" in p for p in ms.validate_sample(tmp_path))


def test_validate_sample_flags_missing_file(tmp_path):
    _write_sample(tmp_path)
    (tmp_path / "clip_000.wav").unlink()
    assert any("missing" in p for p in ms.validate_sample(tmp_path))


def test_validate_sample_flags_empty_reference(tmp_path):
    _write_sample(tmp_path, reference="  ")
    assert any("reference" in p for p in ms.validate_sample(tmp_path))


def test_pick_rows_takes_turns_across_speakers():
    speakers = ["a", "a", "a", "b", "b", "c"]
    assert ms.pick_rows(speakers, n=10, per_speaker=2) == [0, 1, 3, 4, 5]


def test_pick_rows_respects_total_limit():
    speakers = ["a", "a", "b", "b", "c", "c"]
    assert ms.pick_rows(speakers, n=3, per_speaker=2) == [0, 2, 4]


def test_pick_rows_empty_input():
    assert ms.pick_rows([], n=5, per_speaker=2) == []


def _wav_bytes(sr, channels=1, seconds=1.0):
    import io

    shape = (int(sr * seconds),) if channels == 1 else (int(sr * seconds), channels)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(shape, dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


def test_decode_audio_keeps_16k_mono():
    out = ms.decode_audio(_wav_bytes(16000))
    assert out.shape == (16000,)
    assert out.dtype == np.float32


def test_decode_audio_converts_stereo_to_mono():
    out = ms.decode_audio(_wav_bytes(16000, channels=2))
    assert out.ndim == 1


def test_decode_audio_resamples_to_16k():
    out = ms.decode_audio(_wav_bytes(48000))
    assert abs(len(out) - 16000) <= 1


def test_sample_dir_is_per_language():
    assert ms.sample_dir("ky").name == "ky"
    assert ms.sample_dir("en").name == "en"
