import collections
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import code_switch as cs


def test_frequency_list_reads_word_count_lines_and_normalises(tmp_path):
    (tmp_path / "f.txt").write_text("The 10\nphone 4\nl'eau 2\n", encoding="utf-8")
    counts = cs.frequency_list(tmp_path / "f.txt")
    assert counts["the"] == 10 and counts["phone"] == 4 and counts["leau"] == 2  # apostrophe joined like the CDLI-style normaliser


def test_foreign_words_must_be_frequent_there_and_much_rarer_in_kinyarwanda():
    rw = collections.Counter({"data": 3000, "mama": 3000, "parking": 20, "make": 1, "other": 96976})
    lists = {"english": collections.Counter({"data": 10, "mama": 5, "parking": 30, "make": 500, "the": 1000, "go": 400, "other": 8055}),
             "french": collections.Counter({"parking": 5, "bureau": 40, "other": 955})}
    lex = cs.foreign_lexicons(lists, rw, top=10, ratio=5)
    # data, mama: common in Kinyarwanda; other: more common in Kinyarwanda; the, go: shorter than 4 letters
    assert lex == {"english": {"parking", "make"}, "french": {"bureau"}}  # parking went to the first list only
    assert cs.language_of("parking", lex) == "english" and cs.language_of("muraho", lex) == "kinyarwanda"


def test_word_correctness_follows_the_alignment():
    assert cs.word_correctness("a b c d", "a x c d") == [True, False, True, True]
    assert cs.word_correctness("a b c", "a c") == [True, False, True]  # deletion
    assert cs.word_correctness("a b", "a z b") == [True, True]  # insertion does not hurt reference words
    assert cs.word_correctness("a b", "") == [False, False] and cs.word_correctness("", "a") == []


def test_analyse_counts_words_clips_and_errors_per_language():
    lex = {"english": {"phone", "computer"}, "french": set()}
    df = pd.DataFrame({"audio_id": ["c1", "c2", "c3"],
                       "reference": ["mfite phone nshya", "ndashaka computer", "muraho neza"],
                       "prediction": ["mfite phone nshya", "ndashaka kompyuta", "muraho neza"]})
    rows = {r["language"]: r for r in cs.analyse(df, lex)}
    assert rows["english"]["words"] == 2 and rows["english"]["clips"] == 2 and rows["english"]["word_error_percent"] == 50.0
    assert rows["kinyarwanda"]["words"] == 5 and rows["kinyarwanda"]["word_error_percent"] == 0.0
    assert rows["french"]["words"] == 0 and rows["french"]["word_error_percent"] is None
    assert rows["english"]["clip_share_percent"] == round(100 * 2 / 3, 1)
