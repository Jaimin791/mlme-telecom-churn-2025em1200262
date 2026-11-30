"""Training-only PSI reference and bootstrap-calibrated drift warning demonstration.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import ROOT, NUMERIC, CATEGORICAL, SEED


def proportions(frame, reference):
    result = {}
    for feature, settings in reference.items():
        col = frame[feature]
        if settings["kind"] == "numeric":
            values = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            cuts = np.array(settings["cutpoints"])
            bucket = np.searchsorted(cuts, values, side="right")
            bucket[np.isnan(values)] = len(cuts) + 1
            counts = np.bincount(bucket, minlength=len(cuts) + 2)
        else:
            cats = settings["categories"] + ["__OTHER__", "__MISSING__"]
            counts = np.zeros(len(cats))
            for value in col:
                label = (
                    "__MISSING__"
                    if pd.isna(value)
                    else value
                    if value in settings["categories"]
                    else "__OTHER__"
                )
                counts[cats.index(label)] += 1
        # Jeffreys-style pseudocount prevents log(0). This is a finite-sample statistic.
        result[feature] = (counts + 0.5) / (sum(counts) + 0.5 * len(counts))
    return result


def psi_scores(frame, reference):
    actual = proportions(frame, reference)
    result = {}
    for feature, q in actual.items():
        p = np.array(reference[feature]["reference_proportions"])
        result[feature] = float(np.sum((q - p) * np.log(q / p)))
    return result


def run():
    train = pd.read_csv(ROOT / "artifacts/training_reference.csv")
    reference = {}
    for name in NUMERIC:
        reference[name] = {
            "kind": "numeric",
            "cutpoints": np.unique(
                np.quantile(train[name], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
            ).tolist(),
        }
    for name in CATEGORICAL:
        reference[name] = {
            "kind": "categorical",
            "categories": sorted(train[name].dropna().unique().tolist()),
        }
    p = proportions(train, reference)
    for name in reference:
        reference[name]["reference_proportions"] = p[name].tolist()
    rng = np.random.default_rng(SEED)
    maxima = []
    for _ in range(500):
        window = train.iloc[rng.integers(0, len(train), 256)]
        maxima.append(max(psi_scores(window, reference).values()))
    threshold = float(np.quantile(maxima, 0.99))
    monitor = {
        "window_rows": 256,
        "bootstrap_windows": 500,
        "max_psi_warning_threshold": threshold,
        "calibration": "99th percentile of maximum feature PSI over training bootstrap windows; approximate diagnostic, not a validated production false-alarm guarantee",
        "features": reference,
    }
    (ROOT / "artifacts/drift_reference.json").write_text(json.dumps(monitor, indent=2))
    requests = json.loads((ROOT / "reports/test_requests.json").read_text())
    current = pd.DataFrame([r["features"] for r in requests[:256]])
    shifted = current.copy()
    shifted["seconds_of_use"] += int(train.seconds_of_use.max() * 3)
    shifted["tariff_plan"] = "enterprise_future"
    observed = psi_scores(current, reference)
    controlled = psi_scores(shifted, reference)
    assert max(controlled.values()) > threshold
    result = {
        "warning_threshold": threshold,
        "current_window_rows": len(current),
        "current_window_psi": observed,
        "current_window_warning": max(observed.values()) > threshold,
        "controlled_shift_psi": controlled,
        "controlled_shift_warning": max(controlled.values()) > threshold,
        "scope": "Label-free feature-distribution diagnostics only. Controlled shift is synthetic, not observed production drift or evidence of concept drift.",
    }
    (ROOT / "reports/drift_demo.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
