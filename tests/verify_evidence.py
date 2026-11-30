"""Independent metrics and timing verification. Jaimin Ashokkumar Purohit, 2025EM1200262."""

from pathlib import Path
from collections import defaultdict
import csv, json, math, hashlib

P = Path(__file__).resolve().parents[1]


def read(name):
    with (P / "reports" / name).open() as f:
        return list(csv.DictReader(f))


records = read("test_predictions.csv")
y = [int(r["actual"]) for r in records]
n = len(y)
positive = sum(y)
negative = n - positive
reported = {r["model"]: r for r in read("test_metrics.csv")}
allmetrics = {}
for name in ["dummy_prior", "logistic_balanced", "selected"]:
    score = [float(r[name + "_score"]) for r in records]
    prediction = [int(r[name + "_prediction"]) for r in records]
    tn = sum(a == 0 and b == 0 for a, b in zip(y, prediction))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, prediction))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, prediction))
    tp = sum(a == 1 and b == 1 for a, b in zip(y, prediction))
    byscore = defaultdict(lambda: [0, 0])
    for a, s in zip(y, score):
        byscore[s][a] += 1
    cumulative_tp = cumulative_all = 0
    ap = 0.0
    for s in sorted(byscore, reverse=True):
        neg, pos = byscore[s]
        cumulative_tp += pos
        cumulative_all += pos + neg
        ap += (pos / positive) * (cumulative_tp / cumulative_all)
    smaller_neg = 0
    winning_pairs = 0.0
    for s in sorted(byscore):
        neg, pos = byscore[s]
        winning_pairs += pos * (smaller_neg + 0.5 * neg)
        smaller_neg += neg
    auc = winning_pairs / (positive * negative)
    macro = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2
    calc = {
        "average_precision": ap,
        "roc_auc": auc,
        "accuracy": (tn + tp) / n,
        "macro_f1": macro,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / positive,
        "specificity": tn / negative,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "flagged": tp + fp,
        "proxy_penalty_per_record": (10 * fn + fp) / n,
    }
    for k, v in calc.items():
        assert math.isclose(float(reported[name][k]), v, abs_tol=1e-12, rel_tol=0), (
            name,
            k,
        )
    threshold = float(reported[name]["threshold"])
    assert prediction == [int(s >= threshold) for s in score]
    allmetrics[name] = calc
manifest = read("split_manifest.csv")
assert len(manifest) == 3150
parts = {
    key: [r for r in manifest if r["partition"] == key]
    for key in ["train", "validation", "test"]
}
for a, b in [("train", "test"), ("validation", "test"), ("train", "validation")]:
    assert {r["profile_group"] for r in parts[a]}.isdisjoint(
        {r["profile_group"] for r in parts[b]}
    )
assert all(r["partition"] == "train" for r in manifest if int(r["row_index"]) in [0, 1])
assert n == 631 and positive == 100


# Independent linear-interpolated percentile calculation from sorted raw measurements.
def quantile(values, p):
    a = sorted(values)
    index = (len(a) - 1) * p
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    return a[lo] + (a[hi] - a[lo]) * (index - lo)


benchmark = json.loads((P / "reports/benchmark.json").read_text())
timings = read("http_request_timings.csv")
assert len(timings) == 640 and all(r["status"] == "200" for r in timings)
for run in benchmark["runs"]:
    rows = [
        float(r["latency_ms"])
        for r in timings
        if int(r["concurrency"]) == run["concurrency"]
    ]
    assert len(rows) == 320
    for k, q in [("p50_ms", 0.5), ("p95_ms", 0.95), ("p99_ms", 0.99)]:
        assert math.isclose(run[k], quantile(rows, q), abs_tol=1e-9)
    assert math.isclose(
        run["requests_per_second"], 320 / run["wall_seconds"], abs_tol=1e-9
    )
batch = read("http_batch_timings.csv")
for run in benchmark["batch_ablation"]:
    values = [
        float(r["duration_ms"])
        for r in batch
        if int(r["batch_size"]) == run["batch_size"]
    ]
    assert len(values) == 20
    assert math.isclose(run["median_batch_ms"], quantile(values, 0.5), abs_tol=1e-9)
    assert math.isclose(
        run["records_per_second_at_median"],
        run["batch_size"] * 1000 / run["median_batch_ms"],
        abs_tol=1e-7,
    )
with (P / "data/Customer_Churn.csv").open() as f:
    raw = list(csv.DictReader(f))
assert sum(int(r["Charge  Amount"]) == 10 for r in raw) == 7
meta = json.loads((P / "artifacts/metadata.json").read_text())
assert (
    hashlib.sha256((P / "artifacts/model.joblib").read_bytes()).hexdigest()
    == meta["model_sha256"]
)
record = {
    "checks": "PASS",
    "independent_average_precision_and_auc": True,
    "models": allmetrics,
    "test_n": n,
    "test_positive_n": positive,
    "http_measurements_recomputed": 640,
    "source_charge_discrepancy_preserved": True,
    "source_charge_code_10_rows": 7,
}
(P / "reports/independent_verification.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
