import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import rover


def test_align_matches_substitutes_deletes_and_inserts():
    assert rover.align(["a", "b", "c"], ["a", "x", "c"]) == [("a", "a"), ("b", "x"), ("c", "c")]
    assert rover.align(["a", "b", "c"], ["a", "c"]) == [("a", "a"), ("b", None), ("c", "c")]
    assert rover.align(["a", "c"], ["a", "b", "c"]) == [("a", "a"), (None, "b"), ("c", "c")]
    assert rover.align([], ["a"]) == [(None, "a")] and rover.align(["a"], []) == [("a", None)]


def test_majority_fixes_a_substitution_of_the_pivot():
    assert rover.rover(["mu muhanda mubi", "mu muhanda mwiza", "mu muhanda mwiza"]) == "mu muhanda mwiza"


def test_majority_drops_a_word_only_the_pivot_has_and_adds_a_word_the_others_share():
    assert rover.rover(["ni byiza cyane", "ni byiza", "ni byiza"]) == "ni byiza"
    assert rover.rover(["ni byiza", "ni byiza cyane", "ni byiza cyane"]) == "ni byiza cyane"
    assert rover.rover(["byiza", "ni byiza", "ni byiza"]) == "ni byiza"   # insertion before the first pivot word


def test_a_tie_keeps_the_pivot_choice():
    assert rover.rover(["a b", "a c"]) == "a b"
    assert rover.rover(["a b", "a c", "a d"], pivot=0) == "a b"
    assert rover.rover(["a b", "a c", "a d"], pivot=2) == "a d"


def test_rover_handles_empty_hypotheses():
    assert rover.rover(["", "a b", "a b"]) == "a b"
    assert rover.rover(["", "", "a"]) == ""


def test_build_slots_keeps_the_order_of_inserted_words():
    slots = rover.build_slots(["a d", "a b c d"])
    assert slots == [["a", "a"], [None, "b"], [None, "c"], ["d", "d"]]


def test_oracle_pick_takes_the_hypothesis_with_fewest_errors():
    assert rover.oracle_pick("a b c", ["a x c", "a b c", "x y z"]) == 1
    assert rover.oracle_pick("a b", ["a", "a"]) == 0
    assert rover.oracle_pick("a b", ["", "a"]) == 1


def _csv(path, preds, refs=("Mu muhanda.", "N'abantu")):
    pd.DataFrame({"audio_id": ["c2", "c1"], "speaker_id": "RW1", "prompt_type": "text prompt", "audio_length": 3.0,
                  "reference": list(refs), "prediction": preds, "prediction_raw": preds, "loop_fixed": False,
                  "seconds": 0.1}).to_csv(path, index=False)


def test_combine_normalises_and_votes_per_clip(tmp_path):
    for name, preds in (("a", ["mu muhanda", "abantu"]), ("b", ["Mu muhanda", "nabantu"]), ("c", ["mu muhanda", "n'abantu"])):
        _csv(tmp_path / f"{name}.csv", preds)
    frames, shared = rover.load_systems([tmp_path / f"{n}.csv" for n in "abc"])
    assert shared == ["c1", "c2"]
    voted, picked = rover.combine(frames)
    assert voted == ["nabantu", "mu muhanda"] and picked == ["nabantu", "mu muhanda"]
    out = rover.to_frame(frames[0], voted)
    assert list(out["audio_id"]) == ["c1", "c2"] and list(out["prediction"]) == voted


def test_load_systems_rejects_different_references(tmp_path):
    _csv(tmp_path / "a.csv", ["x", "y"])
    _csv(tmp_path / "b.csv", ["x", "y"], refs=("other", "N'abantu"))
    with pytest.raises(AssertionError, match="different references"):
        rover.load_systems([tmp_path / "a.csv", tmp_path / "b.csv"])
