"""PSI arithmetic invariants. Jaimin Ashokkumar Purohit, 2025EM1200262."""

import numpy as np, pandas as pd
from src.monitor import proportions, psi_scores


def test_identical_distribution_zero_psi():
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "category": ["a", "a", "b", "b"]})
    reference = {
        "x": {"kind": "numeric", "cutpoints": [1.0, 2.0]},
        "category": {"kind": "categorical", "categories": ["a", "b"]},
    }
    p = proportions(frame, reference)
    for name in reference:
        reference[name]["reference_proportions"] = p[name].tolist()
    assert all(abs(v) < 1e-12 for v in psi_scores(frame, reference).values())
    shifted = pd.DataFrame(
        {"x": [999.0, 999.0, None, 999.0], "category": ["new", "new", None, "new"]}
    )
    assert all(
        np.isfinite(v) and v > 0 for v in psi_scores(shifted, reference).values()
    )


def test_profile_resampling_keeps_every_group_row_together():
    from src.monitor_validation import profile_positions, sample_profiles

    groups = ["a", "a", "b", "c", "c", "c"]
    indices = sample_profiles(
        profile_positions(groups), np.random.default_rng(42), draws=30
    )
    counts = np.bincount(indices, minlength=len(groups))
    assert counts[0] == counts[1] and counts[3] == counts[4] == counts[5]
    assert counts[0] + counts[2] + counts[3] == 30


def test_warning_rate_intervals_include_boundary_counts():
    from src.monitor_validation import wilson

    low = wilson(0, 500)
    high = wilson(500, 500)
    assert low[0] == 0 and 0 < low[1] < 0.01
    assert high[1] == 1 and 0.99 < high[0] < 1
