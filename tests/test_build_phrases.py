import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_phrases as bp

WIKI = """== Phrase list ==
=== Basics ===
{{infobox|Common signs|; OPEN : Harafunguye
; EXIT : Aho Gusohokera}}
; Hello.
: Muraho. (''mu-r-ahoh'') as neutral greeting. Mwaramutse. (''mu-ara-mutseh'') (in the day)
; Excuse me. (''getting attention'')
: Nyihanganira. (''Nyi-hanga-nirah'')
; I'm sorry.
: Mbabarira. (''Mba-ba-rirah'')
; Excuse me. (''begging pardon'')
: Mbabarira. (''Mba-ba-rirah'')
; My name is ______ .
: Nitwa______ . (''Ni-tua'')
; I can't speak ''name of language'' [well].
: Ntago mvuga izina ry'ururimi [neza ]. (''nta-go'')
=== Numbers ===
; 1
: Rimwe (''rimueh'')
=== Bars ===
; A beer/two beers, please.
: byeri imwe/ byeri ebyiri, ihangane.
=== Problems ===
; I need a [[doctor]].
: Nkeneye '''muganga'''. ('' nk-ene-yie'')
"""


def test_parse_keeps_phrases_and_leaves_out_boxes_skipped_sections_blanks_and_alternatives():
    rows = bp.parse_phrasebook(WIKI)
    assert [(r["topic"], r["english"], r["kinyarwanda"]) for r in rows] == [
        ("Basics", "Hello.", "Muraho."), ("Basics", "Excuse me.", "Nyihanganira."), ("Basics", "I'm sorry.", "Mbabarira."),
        ("Basics", "Excuse me.", "Mbabarira."), ("Problems", "I need a doctor.", "Nkeneye muganga.")]


def test_merge_same_joins_the_meanings_of_phrases_written_the_same():
    rows = bp.parse_phrasebook(WIKI)
    ky = {r["kinyarwanda"]: r["english"] for r in bp.merge_same(rows, "kinyarwanda")}
    assert ky["Mbabarira."] == "I'm sorry. / Excuse me."
    en = {r["english"]: r["kinyarwanda"] for r in bp.merge_same(rows, "english")}
    assert en["Excuse me."] == "Nyihanganira. / Mbabarira."


def test_everyday_list_has_the_phrase_in_the_language_and_the_meaning_in_the_other():
    rows = bp.parse_phrasebook(WIKI)
    ky, en = bp.everyday_list(rows, "ky"), bp.everyday_list(rows, "en")
    assert list(ky.columns) == ["phrase", "meaning", "topic", "source"] and set(ky["source"]) == {"wikivoyage"}
    assert "Muraho." in set(ky["phrase"]) and "Hello." in set(en["phrase"])


def test_similar_pairs_flags_phrases_that_phrase_mode_may_confuse():
    pairs = bp.similar_pairs(["amagi", "amazi", "murakoze cyane"], 0.8)
    assert pairs == [("amagi", "amazi", 0.8)]
