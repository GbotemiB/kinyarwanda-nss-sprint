import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import make_nemo_manifests as mm


def _wav_bytes(seconds, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(np.linspace(0, 440, int(seconds * sr)))).astype("float32"), sr, format="WAV")
    return buf.getvalue()


def _row(audio_id, text, seconds=1.5, speaker="RW001 "):
    return {"audio_id": audio_id, "transcription": text, "speaker_id": speaker, "audio": {"bytes": _wav_bytes(seconds)}}


def test_wav_name_keeps_safe_characters_and_replaces_the_rest():
    assert mm.wav_name("RW002_RW_KIN_037") == "RW002_RW_KIN_037.wav"
    assert mm.wav_name("a/b c") == "a_b_c.wav"


def test_manifest_line_has_the_three_nemo_fields_and_keeps_extra_fields():
    line = json.loads(mm.manifest_line("/x/a.wav", 1.23456, "mu muhanda", audio_id="a1"))
    assert line == {"audio_filepath": "/x/a.wav", "duration": 1.235, "text": "mu muhanda", "audio_id": "a1"}


def test_export_writes_wavs_and_a_manifest_with_cleaned_text(tmp_path):
    rows = [_row("a1", "Mu mu muhanda, Ya!", 1.5), _row("a2", "Ni byiza", 2.0)]
    manifest, n, hours = mm.export_rows(rows, tmp_path, "train")
    assert manifest == tmp_path / "train.json" and n == 2
    assert abs(hours - 3.5 / 3600) < 1e-6
    lines = [json.loads(x) for x in manifest.read_text().splitlines()]
    assert [x["text"] for x in lines] == ["mu mu muhanda ya", "ni byiza"]
    assert lines[0]["speaker_id"] == "RW001"  # trailing space stripped
    for x in lines:
        info = sf.info(x["audio_filepath"])
        assert info.samplerate == 16000 and info.channels == 1 and abs(info.duration - x["duration"]) < 0.01


def test_export_skips_clips_whose_cleaned_text_is_empty(tmp_path):
    manifest, n, _ = mm.export_rows([_row("a1", "... 123 ?!"), _row("a2", "ni byiza")], tmp_path, "dev")
    assert n == 1 and "a1" not in manifest.read_text()


def test_export_resumes_without_decoding_existing_wavs_again(tmp_path, monkeypatch):
    rows = [_row("a1", "mu muhanda"), _row("a2", "ni byiza")]
    mm.export_rows(rows, tmp_path, "train")
    calls = []
    monkeypatch.setattr(mm, "decode_audio", lambda b: calls.append(1))
    manifest, n, _ = mm.export_rows(rows, tmp_path, "train")
    assert calls == [] and n == 2 and len(manifest.read_text().splitlines()) == 2


def test_export_resamples_other_rates_to_16_khz(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(8000, dtype="float32") + 0.01, 8000, format="WAV")
    row = {"audio_id": "a1", "transcription": "ni byiza", "speaker_id": "RW001", "audio": {"bytes": buf.getvalue()}}
    manifest, _, _ = mm.export_rows([row], tmp_path, "train")
    path = json.loads(manifest.read_text())["audio_filepath"]
    assert sf.info(path).samplerate == 16000 and abs(sf.info(path).duration - 1.0) < 0.01


# --- language choice in train_data (the loaders are replaced, nothing is downloaded)
import types

import config
import train_data


def _fake_datasets(monkeypatch, seen):
    class FakeDs:
        def cast_column(self, *a):
            return self

        def filter(self, *a, **k):
            return self

    def load_dataset(repo, data_files, split, verification_mode):
        seen.append((repo, data_files[split]))
        return FakeDs()

    module = types.ModuleType("datasets")
    module.load_dataset, module.Audio = load_dataset, lambda decode: None
    monkeypatch.setitem(sys.modules, "datasets", module)


def test_load_split_reads_the_dataset_of_the_language(monkeypatch):
    seen = []
    _fake_datasets(monkeypatch, seen)
    train_data.load_split("train")
    train_data.load_split("train", language="en")
    assert seen == [(config.KY_REPO, "data/train-*.parquet"), (config.REPOS["en"], "data/train-*.parquet")]


def test_smoke_reads_one_existing_shard_per_language(monkeypatch):
    # Kinyarwanda train has 12 shards and English 6, so a smoke run must name a file that exists in that dataset.
    seen = []
    _fake_datasets(monkeypatch, seen)
    train_data.load_split("train", smoke=True)
    train_data.load_split("train", smoke=True, language="en")
    train_data.load_split("extra", smoke=True, language="en")
    assert [f for _, f in seen] == ["data/train-00000-of-00012.parquet", "data/train-00000-of-00006.parquet",
                                    "data/extra-00000-of-00001.parquet"]


def test_english_smoke_files_cover_the_same_splits_as_kinyarwanda():
    assert set(train_data.EN_SMOKE_FILES) == set(train_data.SMOKE_FILES)


def test_split_speakers_reads_the_metadata_of_the_language(monkeypatch, tmp_path):
    import huggingface_hub
    import pandas as pd

    path = tmp_path / "metadata.csv"
    pd.DataFrame({"speaker_id": ["RW001 ", "RW002"], "split": ["train", "test"]}).to_csv(path, index=False)
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name, repo_type: asked.append(repo) or str(path))
    assert train_data.split_speakers("en") == {"train": {"RW001"}, "test": {"RW002"}}  # trailing space stripped
    assert asked == [config.REPOS["en"]]
