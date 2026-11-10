import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import subset_manifest as sm


def _rows():
    return [{"audio_filepath": f"{s}_{i}.wav", "duration": 2.0, "text": "a", "speaker_id": s} for s in ("A", "B", "C", "D") for i in range(3)]


def test_pick_speakers_is_seeded_sorted_and_keeps_at_least_one():
    assert sm.pick_speakers(list("ABCD"), 0.5, seed=0) == sm.pick_speakers(list("DCBA"), 0.5, seed=0)
    assert len(sm.pick_speakers(list("ABCD"), 0.5)) == 2 and len(sm.pick_speakers(list("ABCD"), 0.01)) == 1
    assert sm.pick_speakers(list("ABCD"), 1.0) == list("ABCD")
    with pytest.raises(AssertionError):
        sm.pick_speakers(list("AB"), 0)


def test_subset_keeps_every_clip_of_the_kept_speakers_only():
    kept, speakers = sm.subset(_rows(), 0.5, seed=1)
    assert len(speakers) == 2 and {r["speaker_id"] for r in kept} == set(speakers) and len(kept) == 6


def test_main_writes_the_subset_and_copies_validation(tmp_path, monkeypatch):
    src = tmp_path / "nemo"
    src.mkdir()
    (src / "train.json").write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    (src / "validation.json").write_text('{"x": 1}\n')
    monkeypatch.setattr(sys, "argv", ["x", "--manifests", str(src), "--out", str(tmp_path / "out"), "--fraction", "0.25"])
    sm.main()
    lines = [json.loads(l) for l in (tmp_path / "out" / "train.json").read_text().splitlines()]
    assert len({l["speaker_id"] for l in lines}) == 1 and len(lines) == 3
    assert (tmp_path / "out" / "validation.json").read_text() == '{"x": 1}\n'
