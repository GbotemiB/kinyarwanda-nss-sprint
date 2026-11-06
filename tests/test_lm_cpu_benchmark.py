import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cpu_benchmark
import lm_cpu_benchmark as lcb


def test_make_row_adds_model_and_beam_search_time_and_fits_the_benchmark_table():
    row = lcb.make_row("nemo+lm", 2, [10.0, 20.0], 3.21, 566, [0.2, 0.4], [0.1, 0.3], "cpu x")
    assert list(row) == cpu_benchmark.COLUMNS
    assert row["clips"] == 2 and row["audio_s"] == 30.0 and row["load_s"] == 3.2
    assert row["median_s_per_clip"] == 0.5 and row["real_time_factor"] == round(1.0 / 30.0, 3)
