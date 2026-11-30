"""Frozen held-out evaluation. Jaimin Ashokkumar Purohit, 2025EM1200262."""

import json, hashlib, math, os
from src.config import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "reports/.mplconfig"))
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
)
from src.config import ROOT, SEED, FN_PENALTY, FP_PENALTY
from src.data_pipeline import load_data


def metrics(y, score, threshold):
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "specificity": float(tn / (tn + fp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged": int(pred.sum()),
        "threshold": float(threshold),
        "proxy_penalty_per_record": float((FN_PENALTY * fn + FP_PENALTY * fp) / len(y)),
    }


def run():
    out = ROOT / "reports"
    art = ROOT / "artifacts"
    meta = json.loads((art / "metadata.json").read_text())
    protocol = json.loads((art / "frozen_protocol.json").read_text())
    assert (
        hashlib.sha256((art / "frozen_protocol.json").read_bytes()).hexdigest()
        == meta["protocol_sha256"]
    )
    assert (
        hashlib.sha256((out / "split_manifest.csv").read_bytes()).hexdigest()
        == protocol["split_manifest_sha256"]
    )
    _, x, y, ids, groups = load_data()
    manifest = pd.read_csv(out / "split_manifest.csv")
    test = manifest.loc[manifest.partition == "test", "row_index"].to_numpy()
    truth = y.iloc[test].to_numpy()
    assert ids.iloc[test].tolist() == protocol["test_ids"]
    pipes = {
        "dummy_prior": joblib.load(art / "dummy_baseline.joblib"),
        "logistic_balanced": joblib.load(art / "logistic_baseline.joblib"),
        "selected": joblib.load(art / "model.joblib"),
    }
    rows = []
    predictions = pd.DataFrame(
        {
            "record_id": ids.iloc[test].to_numpy(),
            "row_index": test,
            "profile_group": groups.iloc[test].to_numpy(),
            "actual": truth,
        }
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, pipe in pipes.items():
        score = pipe.predict_proba(x.iloc[test])[:, 1]
        threshold = protocol["comparison_thresholds"][name]
        m = metrics(truth, score, threshold)
        rows.append({"model": name, **m})
        predictions[name + "_score"] = score
        predictions[name + "_prediction"] = (score >= threshold).astype(int)
        if name != "dummy_prior":
            precision, recall, _ = precision_recall_curve(truth, score)
            ax.plot(recall, precision, label=f"{name}: AP={m['average_precision']:.3f}")
    ax.axhline(
        truth.mean(),
        color="grey",
        linestyle="--",
        label=f"No-skill prevalence={truth.mean():.3f}",
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
        title="Profile-disjoint held-out test set",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "precision_recall.png", dpi=180)
    plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(out / "test_metrics.csv", index=False)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    # Cluster bootstrap: resample predictor-profile groups, retaining all rows within a drawn group.
    rng = np.random.default_rng(SEED)
    unique = predictions.profile_group.unique()
    positions = {
        g: np.flatnonzero(predictions.profile_group.to_numpy() == g) for g in unique
    }
    draws = []
    score = predictions.selected_score.to_numpy()
    for _ in range(500):
        chosen = np.concatenate(
            [positions[g] for g in rng.choice(unique, size=len(unique), replace=True)]
        )
        if len(np.unique(truth[chosen])) < 2:
            continue
        mm = metrics(truth[chosen], score[chosen], meta["threshold"])
        draws.append(
            [mm[k] for k in ["average_precision", "recall", "proxy_penalty_per_record"]]
        )
    intervals = {
        key: [float(v) for v in np.quantile(np.array(draws)[:, i], [0.025, 0.975])]
        for i, key in enumerate(
            ["average_precision", "recall", "proxy_penalty_per_record"]
        )
    }
    summary = {
        "test_rows": len(test),
        "test_positive_rows": int(truth.sum()),
        "test_prevalence": float(truth.mean()),
        "selected_model": meta["model"],
        "metrics": rows,
        "conditional_group_bootstrap_95": intervals,
        "bootstrap_replicates": len(draws),
        "interval_scope": "Conditional on frozen models and this historical sample; omits retraining, selection and future-domain uncertainty.",
        "protocol_sha256": meta["protocol_sha256"],
    }
    (out / "evaluation.json").write_text(json.dumps(summary, indent=2))
    # Label-free request examples for clients and benchmarks. IDs are synthetic corpus row references.
    examples = []
    for i in test:
        record = x.iloc[i].to_dict()
        examples.append(
            {
                "record_id": ids.iloc[i],
                "features": {
                    k: (v if isinstance(v, str) else int(v)) for k, v in record.items()
                },
            }
        )
    (out / "test_requests.json").write_text(json.dumps(examples, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
