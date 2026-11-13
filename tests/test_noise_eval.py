import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import noise_eval as ne


def _snr(clean, mixed):
    noise = mixed - clean
    return 10 * np.log10(ne.power(clean) / ne.power(noise))


@pytest.mark.parametrize("snr", [20, 10, 5, 0])
def test_mix_reaches_the_asked_snr(snr):
    clean = 0.1 * np.sin(np.linspace(0, 400, 16000)).astype(np.float32)
    mixed = ne.mix_at_snr(clean, ne.white_noise(16000, 1), snr)
    assert _snr(clean, mixed) == pytest.approx(snr, abs=0.05)


def test_mix_scales_both_parts_when_it_would_clip_so_the_snr_stays():
    clean = 0.9 * np.sign(np.sin(np.linspace(0, 400, 16000))).astype(np.float32)
    mixed = ne.mix_at_snr(clean, ne.white_noise(16000, 2), 0)
    assert np.max(np.abs(mixed)) <= 0.99 + 1e-6
    scale = np.dot(mixed, clean) / np.dot(clean, clean)  # the clean part was scaled by this factor
    assert _snr(clean * scale, mixed) == pytest.approx(0, abs=0.3)


def test_mix_tiles_short_noise_and_keeps_silent_clips_unchanged():
    clean = np.ones(1000, dtype=np.float32) * 0.1
    assert ne.mix_at_snr(clean, np.ones(10, dtype=np.float32), 10).shape == (1000,)
    silent = np.zeros(500, dtype=np.float32)
    assert np.array_equal(ne.mix_at_snr(silent, ne.white_noise(500, 3), 0), silent)


def test_noise_is_the_same_for_every_model_run():
    assert ne.clip_seed("a1", "white") == ne.clip_seed("a1", "white") != ne.clip_seed("a1", "babble")
    assert np.array_equal(ne.white_noise(100, 5), ne.white_noise(100, 5))


def test_babble_uses_only_other_speakers():
    pool = [({"audio_id": f"c{i}", "speaker_id": "A" if i < 3 else "B"}, np.full(800, float(i + 1), dtype=np.float32)) for i in range(8)]
    # Only speaker B clips (values 4 to 8) may be used for a speaker A target. Each picked clip is brought to unit power,
    # so a constant clip of value v contributes exactly 1 per sample: four talkers sum to 4 everywhere.
    out = ne.babble("c0", "A", 800, pool, seed=1)
    assert np.allclose(out, 4.0)
    with_target_speaker = [(m, a) for m, a in pool if m["speaker_id"] == "A"] + [({"audio_id": "x", "speaker_id": "B"}, np.full(800, 9.0))]
    assert np.allclose(ne.babble("c0", "A", 800, with_target_speaker, seed=1), 1.0)  # the one other-speaker clip only


def test_recording_segment_is_a_seeded_slice_or_a_tile():
    rec = np.arange(1000, dtype=np.float32)
    a, b = ne.recording_segment(rec, 100, 7), ne.recording_segment(rec, 100, 7)
    assert np.array_equal(a, b) and np.array_equal(a, np.arange(a[0], a[0] + 100))
    assert ne.recording_segment(rec[:30], 100, 7).shape == (100,)


def test_conditions_start_with_clean_then_every_noise_at_every_snr():
    assert ne.conditions(["white", "babble"], [10, 0]) == [("clean", None), ("white", 10), ("white", 0), ("babble", 10), ("babble", 0)]


def test_demand_names_map_to_existing_environments():
    assert ne.DEMAND == {"cafeteria": "PCAFETER", "traffic": "STRAFFIC"}
    assert "{env}" in ne.DEMAND_URL


def test_denoise_none_returns_the_clips_unchanged():
    clips = [np.ones(100, dtype=np.float32)]
    assert ne.denoise(clips, "none") is clips


def test_noisereduce_keeps_length_and_lowers_white_noise():
    rng = np.random.default_rng(0)
    t = np.arange(32000) / ne.SR
    tone = (0.3 * np.sin(2 * np.pi * 440 * t) * (t > 1)).astype(np.float32)  # 1 s of noise only, then tone + noise
    noisy = tone + 0.05 * rng.standard_normal(len(t)).astype(np.float32)
    out = ne.denoise([noisy], "noisereduce")[0]
    assert out.shape == noisy.shape and out.dtype == np.float32
    assert ne.power(out[:16000]) < 0.2 * ne.power(noisy[:16000])  # the noise-only part is much quieter


def test_fit_length_cuts_or_pads():
    assert ne.fit_length(np.ones(10), 7).shape == (7,)
    padded = ne.fit_length(np.ones(5), 8)
    assert padded.shape == (8,) and padded[5:].sum() == 0


def test_deepfilter_needs_the_program():
    with pytest.raises(AssertionError):
        ne.denoise([np.zeros(10, dtype=np.float32)], "deepfilter", deepfilter_bin="/no/such/program")
