# Customer Churn Scoring Service

**Jaimin Ashokkumar Purohit, BITS ID 2025EM1200262**

Machine Learning Model Engineering, Graded Assignment 1, LUMEN 7211

29 November 2026

A mini production ML system for a three-month customer-churn planning horizon. It includes a leakage audit, fitted preprocessing/model artifacts, a FastAPI inference interface, real local HTTP profiling, robustness tests and a training-only feature-drift reference. This is an engineering prototype on an anonymised historical benchmark, not a deployed retention programme.

## Quickstart

The saved run uses Python 3.13.13. Create an isolated environment with the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000 --workers 1
```

The committed artifacts allow scoring immediately. No training or source CSV read occurs during a prediction request. In a second terminal:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"record_id":"example-001","features":{"call_failures":8,"complaints":0,"subscription_months":38,"charge_band":0,"seconds_of_use":4370,"call_frequency":71,"sms_frequency":5,"distinct_called_numbers":17,"tariff_plan":"pay_as_you_go"}}'
```

The response contains `record_id`, `risk_score`, `flag_for_retention`, the frozen `threshold`, `model_version` and input-quality `warnings`. `risk_score` is an uncalibrated positive-class score, not a verified probability. The flag prioritises a retention review. It does not establish the effect or profitability of contacting a customer.

## Input contract

Each `/predict` request has one `record_id` and a `features` object. The ID is metadata and never enters the model. Unknown fields, including a supplied target, are rejected. Numeric inputs must be strict integers, not strings, booleans, NaN or infinities. Counts use a nonnegative signed 32-bit wire contract. Values outside the training range are accepted within that contract but produce warnings, without clipping or silent replacement. The integer ceiling is a numerical input-contract guard, not a claim about physically plausible customer behaviour.

| Feature | Meaning |
|---|---|
| `call_failures` | Source number of call failures |
| `complaints` | 0 = no complaint, 1 = complaint |
| `subscription_months` | Total subscription length in months |
| `charge_band` | Ordinal charge code, not a monetary amount |
| `seconds_of_use` | Total seconds of calls |
| `call_frequency` | Total number of calls |
| `sms_frequency` | Total number of text messages |
| `distinct_called_numbers` | Source count of distinct called numbers |
| `tariff_plan` | `pay_as_you_go` or `contract`; a future unknown string is accepted with a warning |

Individual omitted/null values use training-fitted imputation. All features absent is invalid. Categorical encoding ignores an unseen category and the response warns the caller. `/predict-batch` accepts 1-128 records with unique IDs within the batch and uses vectorised scoring. Batching improves throughput by sharing transformation/model overhead.

**Documented source discrepancy:** UCI describes charge codes 0-9, but seven rows in the downloaded CSV have code 10. The model retains those records and the serving contract accepts 0-10. Code 11 is outside the contract. The discrepancy is not silently repaired or interpreted as currency.

## Data, splits and leakage audit

`data/SOURCE.md` contains the UCI dataset citation, CC BY 4.0 attribution and the raw CSV checksum. The unchanged public CSV has 3,150 rows and 495 positive churn labels. UCI defines predictors from the first nine months and labels at month 12, giving a three-month planning gap. There are no calendar cutoffs or customer IDs in the supplied CSV, so the evaluation is cross-sectional rather than evidence of future-time generalisation.

The initial schema inspection previewed source rows 0 and 1. Their predictor-profile groups are assigned to training: the splitter chooses the first stratified group fold excluding those groups from test, then from validation. The rule uses group membership, not model performance. The selected outer/inner fold indices are recorded in `reports/data_audit.json`.

All identical selected-predictor profiles stay in one partition, including profiles with conflicting labels. This is a conservative overlap control, not proof that each group is one customer. The raw data contains 300 exact duplicate rows, 365 repeated selected-predictor rows and 18 predictor groups with differing labels. No rows are discarded for those reasons. The final split is 1,892 training, 627 validation and 631 test rows, with disjoint profile groups.

The nine selected features exclude Status, Customer Value, Age and Age Group. UCI says Status is also a nine-month attribute, so its exclusion is a conservative design choice, not proof that it leaks the future label. Customer Value is omitted because its calculation is not specified. Age fields are omitted to reduce unnecessary demographic inputs; this alone does not establish fairness.

Every imputer, scaler and encoder is fitted on training rows only. Seven candidates (one balanced Logistic Regression and six weighted Random Forest configurations) use validation average precision for selection. A dummy-prior baseline is also retained. The selected model is not refitted on validation. Model selection, baseline thresholds and the operating threshold are frozen before test scoring in `artifacts/frozen_protocol.json`.

## Model metrics and the decision policy

Average precision (AP) is the primary ranking metric. It is the non-interpolated recall-weighted precision summary, not a trapezoidal PR-area calculation. ROC-AUC, macro F1, precision, recall, specificity, confusion counts and an illustrative proxy penalty provide additional context.

The operating policy assigns a missed churner a penalty of 10 units and a false alarm 1 unit. This is a stated business assumption, not a measured financial cost or a contractual target. Validation chooses the threshold minimising `(10*FN + FP)/N`. Each baseline uses the same validation policy. The dummy therefore flags every test customer under this assumed ratio. Test labels do not tune thresholds.

Results are saved in `reports/test_metrics.csv`, full per-record scores in `test_predictions.csv`, and conditional 95% group-bootstrap intervals in `evaluation.json`. Intervals resample predictor groups and keep each group's rows together. They omit retraining, model selection and future-domain uncertainty. Class weighting and threshold tuning do not calibrate the scores.

## Reproduce from raw data

The following command creates a clean directory, copies only source/tests/raw data, trains from scratch, evaluates, builds the monitoring reference, runs tests and starts/stops a local server for real HTTP profiling:

```bash
python reproduce.py --output ../churn_reproduction
```

Use a new output directory each time. It intentionally refuses to overwrite existing results. To skip only the socket-based profiling when local port binding is unavailable:

```bash
python reproduce.py --output ../churn_reproduction_no_http --skip-profile
```

The full run requires permission to bind a loopback socket. The saved evidence uses the full path, including HTTP profiling. The replay should reproduce splits, scores and decisions within numeric tolerance. Timing values and the binary artifact checksum can differ across environments. The pinned dependency stack currently emits one upstream Starlette/httpx compatibility deprecation warning in tests; it does not prevent their execution.

Individual stages, in a clean project directory with empty `artifacts/` and `reports/`, are:

```bash
python -m src.train
python -m src.evaluate
python -m src.monitor
python -m src.monitor_validation
python -m pytest -q
python -m serving.profile_local
```

## Profiling and robustness

`serving/benchmark.py` measures 320 unique held-out requests at concurrency 1 and another 320 at concurrency 4, excluding 20 warmups. It records every status and client latency, computes p50/p95/p99, and measures throughput from wall time. Batch sizes 1, 32 and 128 each have 20 repeats. A loaded-pipeline comparison uses the same scoring implementation. CSV files retain individual timings so percentiles can be recomputed.

Measurements use one local uvicorn worker and persistent loopback HTTP connections. They include request parsing, validation and scoring, but exclude WAN/TLS, cold startup, autoscaling and production load. More concurrency is not assumed to improve latency. `/metrics` exposes status counters and a bounded 1,000-request latency window. Structured logs contain request path, status and latency without feature payloads.

`python -m tests.verify_evidence` independently recomputes AP, ROC-AUC, confusion metrics and timing percentiles from the saved CSV files. Tests cover all frozen test predictions, training-only imputation, disjoint groups, missing values, unknown tariff codes, accepted extreme integers, malformed/extra fields, NaN, batch limits/ID uniqueness, missing/tampered artifacts, a metadata threshold that is non-finite or differs from the frozen protocol, and controlled scoring failure. A startup/load failure returns 503 from readiness and scoring. An unexpected scoring failure also makes readiness fail until a supervised restart reloads trusted artifacts. The service does not fabricate an alternative prediction.

Artifact SHA256 checks detect mismatches, not authenticity. Load only artifacts from a trusted source. Joblib deserialisation is not a safe interface for user-supplied files. The API accepts feature records, never artifact paths/uploads.

## Monitoring and reliability blueprint

`src/monitor.py` fits numeric decile bins and categorical/missing/unknown buckets on training data only. It calculates PSI with a 0.5 pseudocount. The initial warning threshold is the 99th percentile of the maximum feature PSI across 500 training-bootstrap windows of 256 rows. This is an empirical starting point, not a validated production false-alarm guarantee.

The saved demonstration includes both an unmodified held-out window and a controlled synthetic shift. The unmodified window also exceeds the initial warning threshold slightly. That result exposes sensitivity to cohort/group differences and finite samples. It is not proof of concept drift. A real pilot should recalibrate warnings on stable prospective windows rather than automatically retrain after a single PSI warning.

A proposed operational policy is to investigate two consecutive PSI warnings with at least 256 scored records per window, monitor missing/unknown rates separately, and page on failed readiness or any unexpected 5xx in a small pilot. Latency review compares sustained p95 with a load-tested baseline, rather than claiming a production SLO from local measurements. Monitor actual churn quality only after the three-month labels mature, joining decision time, model version and record ID. Review AP, recall and proxy penalties with uncertainty across stable cohorts. Data drift is not the same as concept drift. Retraining requires verified labels, a new leak-free backtest and an approval/rollback gate; this repository does not implement an automatic production retraining scheduler.

The report makes the proposed pilot rules concrete: review p95 above twice a matched-load pilot baseline for three five-minute windows with at least 100 requests each; review missing or unknown-input rates above 1% for two 256-record windows; and investigate an AP drop of at least 0.10 from the frozen 0.874 reference in two monthly mature cohorts with at least 30 positive outcomes each. These are provisional investigation triggers, not empirically validated production guarantees. Quantify uncertainty, check case mix and recalibrate on stable prospective cohorts before using them. Persistent feature collection, outcome joins and alert delivery are not implemented by the local API.

### Group-aware warning-rate study

`src/monitor_validation.py` draws 256 complete predictor profiles per window, retaining all rows within each sampled profile. Training-only bins/proportions remain unchanged. Five hundred training windows (seed 4201) calibrate a candidate maximum-PSI threshold of 0.1367. Independently seeded training and validation resamples (500 each, seeds 4202/4203) give original-threshold warning rates of 8.0% and 39.6%, versus 1.6% and 12.0% at the candidate. Wilson intervals and all 1,500 window records are saved. Row counts vary because profile sizes vary. These are conditional resampling diagnostics, not measured prospective false-alarm rates; validation cohort stability is not proven. The candidate is not automatically deployed. The original threshold, disclosed test-window warning and frozen classifier/test benchmark are retained. The complete rebuild includes this study and 25 regression checks.

## Optional container recipe

A minimal serving dependency lock and non-root Dockerfile are provided:

```bash
docker build -t mlme-churn:local .
docker run --rm -p 127.0.0.1:8000:8000 mlme-churn:local
```

The local Docker daemon was not running, so container build/runtime results are not claimed. The required pinned-Python path was executed. The base `python:3.13-slim` tag should be replaced by an immutable tested digest for a real release. Production deployment would also require appropriate authentication, TLS, resource limits and operational supervision. No cloud or public API deployment occurred.

## Repository layout

```text
artifacts/           fitted pipelines, frozen protocol, metadata and drift reference
data/                attributed raw UCI CSV
src/                 ingestion/splits, training, evaluation and monitoring
serving/             schemas, artifact loader, API and HTTP profiling
tests/               regression tests
reports/             saved metrics, predictions, figures and raw timing evidence
requirements.txt     complete tested environment lock
requirements-serving.txt  smaller serving dependency lock
reproduce.py         clean-directory reproduction entry point
Dockerfile           optional, not locally executed
```

Source references: UCI Iranian Churn dataset; scikit-learn Pipeline, StratifiedGroupKFold, RandomForestClassifier and metric documentation; FastAPI and Pydantic official documentation. The PDF provides the complete reference list and interpretation.
