# Saved evidence

Jaimin Ashokkumar Purohit, 2025EM1200262.

- `data_audit.json` and `split_manifest.csv`: cohort counts, feature decisions and exact row/profile partitions.
- `validation_models.csv` and `validation_thresholds.csv`: training-only model fits and validation selection evidence.
- `test_metrics.csv`, `test_predictions.csv`, `evaluation.json`: frozen held-out results and conditional group-bootstrap intervals.
- `precision_recall.png`: ranking comparison on the same held-out profiles.
- `benchmark.json`, `http_request_timings.csv`, `http_batch_timings.csv`, `loaded_pipeline_timings.csv`: real loopback HTTP and vectorisation measurements.
- `drift_demo.json`: unmodified and deliberately shifted feature windows; not production drift measurements.
- `monitor_validation.json`, `monitor_calibration_windows.csv`, `monitor_evaluation_windows.csv`: independently seeded complete-profile calibration/evaluation and conditional warning-rate intervals; no test rows or labels.
- `test_summary.json`: regression-test result from the clean rebuild.
- `independent_verification.json`: independently recomputed metrics and timing summaries.
- `reproduction_summary.json`: fresh-directory rebuild and exact source/model/score comparisons with the release files.

The accompanying PDF is the single file required by LUMEN. This repository supplies code proof and reproducible engineering evidence.
