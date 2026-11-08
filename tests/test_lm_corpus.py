import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lm_corpus as lc


def test_clean_lines_cleans_like_a_training_target_and_drops_empty_lines():
    lines = ["Umusaza aganira n’umuyobozi w’akarere.", "  ", "123 !!!", "Mu mu muhanda"]
    assert lc.clean_lines(lines) == ["umusaza aganira n'umuyobozi w'akarere", "mu mu muhanda"]


def test_read_cv_reads_the_files_in_order_and_removes_duplicates(tmp_path):
    (tmp_path / "a.txt").write_text("Ni byiza.\nMuraho neza.\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ni byiza\nIgihugu cyacu.\n", encoding="utf-8")
    assert lc.read_cv(tmp_path, files=["a.txt", "b.txt"]) == ["ni byiza", "muraho neza", "igihugu cyacu"]


def test_split_transcripts_uses_only_the_asked_split():
    metadata = pd.DataFrame({"split": ["train", "test", "extra", "train"], "transcription": ["Ni byiza", "Test one", "Extra one", "Muraho"]})
    assert lc.split_transcripts(metadata, "train") == ["ni byiza", "muraho"]
    assert lc.split_transcripts(metadata, "test") == ["test one"]


def test_mix_puts_common_voice_once_and_the_train_lines_weight_times():
    assert lc.mix(["a b"], ["c d", "e f"], 2) == ["a b", "c d", "e f", "c d", "e f"]
    with pytest.raises(AssertionError, match="at least 1"):
        lc.mix(["a"], ["b"], 0)


def test_leakage_report_counts_identical_sentences_and_out_of_vocabulary_words():
    corpus = ["ni byiza cyane", "muraho neza"]
    report = lc.leakage_report(corpus, ["ni byiza cyane", "muraho cyane", "igihugu cyacu"])
    assert report == {"sentences": 3, "identical_sentences": 1, "words": 7, "oov_percent": round(100 * 2 / 7, 1)}


def test_fetch_cv_downloads_only_missing_files(tmp_path, monkeypatch):
    asked = []

    class Reply:
        def __init__(self, url):
            self.url = url

        def read(self):
            return b"x"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(lc.urllib.request, "urlopen", lambda url, timeout: (asked.append(url), Reply(url))[1])
    (tmp_path / "a.txt").write_text("already here")
    paths = lc.fetch_cv(tmp_path, base="https://example.org/", files=["a.txt", "b.txt"])
    assert asked == ["https://example.org/b.txt"] and [p.name for p in paths] == ["a.txt", "b.txt"]
    assert (tmp_path / "a.txt").read_text() == "already here" and (tmp_path / "b.txt").read_bytes() == b"x"


def test_the_list_of_common_voice_files_has_no_duplicates_and_covers_partner_2_to_18():
    assert len(lc.CV_FILES) == len(set(lc.CV_FILES)) == 19 and "partner-18.rw.txt" in lc.CV_FILES


def test_language_paths_keep_the_kinyarwanda_defaults():
    base, files, cv_dir, out = lc.language_paths("ky")
    assert (base, files, cv_dir, out) == (lc.CV_BASE, lc.CV_FILES, lc.LM_DIR / "cv_rw", lc.LM_DIR)


def test_english_paths_use_the_english_common_voice_folder_and_a_separate_output_folder():
    base, files, cv_dir, out = lc.language_paths("en")
    assert base.endswith("/server/data/en/") and "wiki.en.txt" in files and "sentence-collector.txt" in files
    assert out.name == "lm_text_en" and cv_dir.parent == out and out != lc.LM_DIR  # never mixes with the Kinyarwanda corpus
    assert len(files) == len(set(files)) and "LICENSE" not in files


def test_english_text_keeps_apostrophes_and_drops_punctuation():
    assert lc.clean_lines(["The girl's dog, isn't it?", "It costs 20 dollars."]) == ["the girl's dog isn't it", "it costs dollars"]


def test_split_sentences_splits_articles_at_line_breaks_and_sentence_ends():
    assert lc.split_sentences("Ni byiza. Muraho!\nIgihugu cyacu?  Yego") == ["Ni byiza.", "Muraho!", "Igihugu cyacu?", "Yego"]
    assert lc.split_sentences("  \n") == []


def test_read_source_reads_parquet_columns_tsv_first_field_and_lines(tmp_path):
    pd.DataFrame({"text": ["Ni byiza.", "Muraho"], "label": [1, 2]}).to_parquet(tmp_path / "a.parquet")
    (tmp_path / "b.tsv").write_bytes("Uruvunge rw’abatuye\tThe crowd\nAmuhamagara\tHe called\n".encode("cp1252"))
    (tmp_path / "c.txt").write_text("Umurongo wa mbere\nUwa kabiri\n", encoding="utf-8")
    assert lc.read_source([tmp_path / "a.parquet"], "parquet:text") == ["Ni byiza.", "Muraho"]
    assert lc.read_source([tmp_path / "b.tsv"], "tsv:0") == ["Uruvunge rw’abatuye", "Amuhamagara"]  # cp1252 fallback
    assert lc.read_source([tmp_path / "c.txt"], "lines") == ["Umurongo wa mbere", "Uwa kabiri"]


def test_dedupe_keeps_order_and_skips_lines_already_seen():
    seen = {"a"}
    assert lc.dedupe(["b", "a", "c", "b"], seen) == ["b", "c"] and seen == {"a", "b", "c"}


def test_extra_sources_have_a_reader_for_every_entry():
    for repo, files, how in lc.EXTRA_SOURCES.values():
        assert files and how.split(":")[0] in ("parquet", "tsv", "lines")
