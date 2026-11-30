"""Label-free, group-aware investigation of provisional PSI warning rates.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from collections import defaultdict
from statistics import NormalDist
import json
import numpy as np
import pandas as pd
from src.config import ROOT
from src.data_pipeline import load_data
from src.monitor import psi_scores


def profile_positions(groups):
    """Each unit contains all rows of one predictor profile; labels are not used."""
    positions = defaultdict(list)
    for index, group in enumerate(groups):
        positions[str(group)].append(index)
    return [np.asarray(positions[key], dtype=int) for key in sorted(positions)]


def sample_profiles(positions, rng, draws=256):
    """Resample entire profiles; repeated groups repeat all their rows together."""
    selected = rng.integers(0, len(positions), draws)
    return np.concatenate([positions[i] for i in selected])


def wilson(successes, total):
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Valid binomial counts required")
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(max(0, centre - half)), float(min(1, centre + half))]


def windows(frame, groups, reference, seed, repetitions=500):
    positions = profile_positions(groups)
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(repetitions):
        indices = sample_profiles(positions, rng)
        rows.append(
            {
                "window": index + 1,
                "profile_draws": 256,
                "rows": len(indices),
                "max_psi": max(psi_scores(frame.iloc[indices], reference).values()),
            }
        )
    return rows


def run():
    artifact = ROOT / "artifacts"
    reports = ROOT / "reports"
    reference = json.loads((artifact / "drift_reference.json").read_text())
    _, features, _, _, groups = load_data()
    manifest = pd.read_csv(reports / "split_manifest.csv")
    tr = manifest.loc[manifest.partition == "train", "row_index"].to_numpy()
    va = manifest.loc[manifest.partition == "validation", "row_index"].to_numpy()
    # Test rows and all outcome labels are excluded from this study.
    train = features.iloc[tr].reset_index(drop=True)
    validation = features.iloc[va].reset_index(drop=True)
    calibration = windows(train, groups.iloc[tr].tolist(), reference["features"], 4201)
    candidate = float(np.quantile([r["max_psi"] for r in calibration], 0.99))
    pd.DataFrame(calibration).to_csv(
        reports / "monitor_calibration_windows.csv", index=False
    )
    rates = []
    evaluation = []
    for name, frame, ids, seed in [
        ("training_resamples", train, groups.iloc[tr].tolist(), 4202),
        ("validation_resamples", validation, groups.iloc[va].tolist(), 4203),
    ]:
        draws = windows(frame, ids, reference["features"], seed)
        for row in draws:
            row.update(
                cohort=name,
                original_warning=row["max_psi"]
                > reference["max_psi_warning_threshold"],
                candidate_warning=row["max_psi"] > candidate,
            )
        evaluation.extend(draws)
        for policy, threshold in [
            ("original_row_bootstrap", reference["max_psi_warning_threshold"]),
            ("group_candidate", candidate),
        ]:
            flagged = sum(r["max_psi"] > threshold for r in draws)
            rates.append(
                {
                    "cohort": name,
                    "threshold_policy": policy,
                    "threshold": threshold,
                    "windows": len(draws),
                    "warnings": flagged,
                    "warning_fraction": flagged / len(draws),
                    "conditional_monte_carlo_95": wilson(flagged, len(draws)),
                    "min_window_rows": min(r["rows"] for r in draws),
                    "max_window_rows": max(r["rows"] for r in draws),
                }
            )
    pd.DataFrame(evaluation).to_csv(
        reports / "monitor_evaluation_windows.csv", index=False
    )
    result = {
        "student": "Jaimin Ashokkumar Purohit",
        "student_id": "2025EM1200262",
        "calibration_windows": 500,
        "evaluation_windows_per_cohort": 500,
        "profile_draws_per_window": 256,
        "seeds": {
            "training_calibration": 4201,
            "training_evaluation": 4202,
            "validation_evaluation": 4203,
        },
        "original_threshold": reference["max_psi_warning_threshold"],
        "group_candidate_threshold": candidate,
        "rates": rates,
        "reference": "Training-only bins/proportions are unchanged. All rows of each sampled profile stay together; row counts vary.",
        "separation": "Candidate threshold is fixed from training calibration windows before evaluating the independent-seed training and validation windows. No test rows or outcomes enter the study.",
        "limits": "Conditional resampling diagnostics, not independent prospective stream windows or validated production false-positive rates. Validation cohort stability is assumed, not proven. Wilson intervals measure Monte Carlo warning-count uncertainty, not future-domain uncertainty.",
        "decision": "Retain the original demonstrator threshold and disclosed test-window warning. The candidate is a calibration study, not an approved production replacement or automatic retraining trigger.",
    }
    (reports / "monitor_validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run()
