import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import fluent_wer as fw


def test_fluent_cdli_removes_repetitions_then_normalises():
    assert fw.fluent_cdli("Mu mu mu gihe n'abantu.") == "mu gihe nabantu"
    assert fw.fluent_cdli("nyo nyohereza mu muhanda") == "nyohereza mu muhanda"


def test_scores_reward_a_model_that_drops_repetitions_only_in_the_fluent_views():
    df = pd.DataFrame({"reference": ["ndashaka ndashaka kugura imyenda"], "prediction": ["ndashaka kugura imyenda"]})
    s = fw.scores(df)
    assert s == {"verbatim": 25.0, "fluent_ref": 0.0, "fluent_both": 0.0}


def test_scores_fluent_both_forgives_repetitions_the_model_writes():
    df = pd.DataFrame({"reference": ["ndashaka kugura"], "prediction": ["ndashaka ndashaka kugura"]})
    assert fw.scores(df) == {"verbatim": 50.0, "fluent_ref": 50.0, "fluent_both": 0.0}


def test_pooled_skips_empty_references():
    assert fw.pooled(["a b", ""], ["a", "x"]) == 50.0
