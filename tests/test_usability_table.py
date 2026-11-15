import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import usability_table as ut  # noqa: E402


def _bench():
    rows = []
    for t, s in [(10, 0.3), (4, 0.4), (2, 0.6)]:
        rows.append({"model": "nemo-ky-10ep-noise-int8", "threads": t, "model_mb": 196, "median_s_per_clip": s, "max_s_per_clip": s * 2,
                     "real_time_factor": s / 15, "peak_rss_gb": 1.1 + t / 100, "cpu": "Apple M1 Pro", "cpu_busy_pct": 5.0})
    rows.append({"model": "unknown-model", "threads": 2, "model_mb": 1, "median_s_per_clip": 1, "max_s_per_clip": 1,
                 "real_time_factor": 1, "peak_rss_gb": 1, "cpu": "x", "cpu_busy_pct": 1})
    return pd.DataFrame(rows)


def _summaries():
    ky = pd.DataFrame([
        {"model": "nemo-ctc-ky-ft-10ep-noise", "split": "test", "clips": 1169, "WER_cdli": 38.5, "CER_cdli": 13.0, "loops": 0},
        {"model": "nemo-ctc-ky-ft-10ep-noise", "split": "test", "clips": 200, "WER_cdli": 99.0, "CER_cdli": 99.0, "loops": 0},
        {"model": "nemo-ctc-ky-ft-10ep-noise", "split": "validation", "clips": 518, "WER_cdli": 44.6, "CER_cdli": 19.2, "loops": 0},
    ])
    return {"ky": ky, "en": pd.DataFrame(columns=["model", "split", "clips", "WER", "CER", "loops"])}


def _phrases():
    return pd.DataFrame([{"model": "nemo-ctc-ky-ft-10ep", "query": "as output", "top1_acc": 90.0},
                         {"model": "nemo-ctc-ky-ft-10ep", "query": "repetitions removed first", "top1_acc": 96.2}])


def test_accuracy_comes_from_the_full_test_split_not_a_sample_or_dev():
    acc = ut.accuracy(_summaries(), "ky", "nemo-ctc-ky-ft-10ep-noise")
    assert acc == {"test_clips": 1169, "WER": 38.5, "CER": 13.0, "loops": 0}


def test_table_has_one_row_per_known_model_with_costs_per_thread_count():
    t = ut.build(_bench(), _summaries(), _phrases())
    assert list(t["model"]) == ["nemo-ky-10ep-noise-int8"]  # unknown models are left out
    r = t.iloc[0]
    assert (r["s_per_clip_2t"], r["s_per_clip_4t"], r["s_per_clip_10t"]) == (0.6, 0.4, 0.3)
    assert r["slowest_clip_2t_s"] == 1.2 and r["peak_ram_gb"] == 1.2 and r["size_mb"] == 196
    assert r["WER"] == 38.5 and r["phrase_top1"] == 96.2


def test_missing_thread_counts_and_phrase_results_stay_empty():
    bench = _bench()
    bench = bench[bench["threads"] != 4]
    t = ut.build(bench, _summaries(), _phrases().iloc[:0])
    assert pd.isna(t.iloc[0]["s_per_clip_4t"]) and pd.isna(t.iloc[0]["phrase_top1"])
    assert "| ky |" in ut.markdown(t)


def test_every_benchmarked_model_has_an_accuracy_entry():
    script = (Path(__file__).resolve().parent.parent / "scripts" / "cpu_benchmark_all.sh").read_text()
    names = [w for line in script.splitlines() if line.startswith(("KY=", "EN=")) for w in line.split("=", 1)[1].strip('"').split()]
    assert names and all(n in ut.ACCURACY for n in names)


def test_models_without_a_recorded_size_use_the_known_size():
    bench = _bench().replace({"nemo-ky-10ep-noise-int8": "whisper-ky-cdli"})
    bench["model_mb"] = None
    summaries = _summaries()
    summaries["ky"] = summaries["ky"].replace({"nemo-ctc-ky-ft-10ep-noise": "whisper-ky-cdli"})
    t = ut.build(bench, summaries, _phrases())
    assert t.iloc[0]["size_mb"] == 6170 and t.iloc[0]["WER"] == 38.5
