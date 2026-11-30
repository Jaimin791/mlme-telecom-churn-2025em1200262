"""Train on training rows only. Select settings/threshold on validation; freeze before testing.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
import json, hashlib, time, platform, importlib.metadata
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from src.config import (
    ROOT,
    FEATURES,
    NUMERIC,
    CATEGORICAL,
    SEED,
    FN_PENALTY,
    FP_PENALTY,
)
from src.data_pipeline import save_split


def preprocessing(scale=False):
    numeric = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        numeric.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric), NUMERIC),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidates():
    choices = [
        (
            "logistic_balanced",
            LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED
            ),
            True,
        )
    ]
    for depth in [6, 12, None]:
        for leaf in [5, 15]:
            choices.append(
                (
                    f"rf_depth_{depth}_leaf_{leaf}",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=depth,
                        min_samples_leaf=leaf,
                        class_weight="balanced_subsample",
                        random_state=SEED,
                        n_jobs=1,
                    ),
                    False,
                )
            )
    return choices


def threshold_curve(y, scores):
    # All validation operating points plus boundary decisions. No test labels are passed here.
    thresholds = np.unique(np.r_[0.0, scores, 1.0000000001])
    rows = []
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(y, scores >= t, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(t),
                "false_negative": int(fn),
                "false_positive": int(fp),
                "true_positive": int(tp),
                "true_negative": int(tn),
                "proxy_penalty_per_record": float(
                    (FN_PENALTY * fn + FP_PENALTY * fp) / len(y)
                ),
            }
        )
    return pd.DataFrame(rows)


def run():
    out = ROOT / "reports"
    art = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    art.mkdir(exist_ok=True)
    if (art / "model.joblib").exists():
        raise FileExistsError(
            "Use a clean checkout or preserve/remove the prior generated artifacts before retraining."
        )
    raw, x, y, ids, groups, parts, manifest, audit = save_split(out)
    tr, va = parts["train"], parts["validation"]
    models = {}
    trials = []
    dummy = Pipeline(
        [
            ("preprocessor", preprocessing()),
            ("model", DummyClassifier(strategy="prior")),
        ]
    )
    dummy.fit(x.iloc[tr], y.iloc[tr])
    models["dummy_prior"] = dummy
    for order, (name, estimator, scale) in enumerate(candidates()):
        pipe = Pipeline([("preprocessor", preprocessing(scale)), ("model", estimator)])
        start = time.perf_counter()
        pipe.fit(x.iloc[tr], y.iloc[tr])
        seconds = time.perf_counter() - start
        score = pipe.predict_proba(x.iloc[va])[:, 1]
        ap = average_precision_score(y.iloc[va], score)
        trials.append(
            {
                "model": name,
                "order": order,
                "validation_average_precision": float(ap),
                "fit_seconds": seconds,
            }
        )
        models[name] = pipe
    trials = pd.DataFrame(trials).sort_values(
        ["validation_average_precision", "order"], ascending=[False, True]
    )
    selected = trials.iloc[0].model
    pipe = models[selected]
    curve = threshold_curve(y.iloc[va], pipe.predict_proba(x.iloc[va])[:, 1])
    # Ties use fewer missed churners, then fewer false alarms, then the larger threshold.
    row = curve.sort_values(
        ["proxy_penalty_per_record", "false_negative", "false_positive", "threshold"],
        ascending=[True, True, True, False],
    ).iloc[0]
    threshold = float(row.threshold)
    trials.to_csv(out / "validation_models.csv", index=False)
    curve.to_csv(out / "validation_thresholds.csv", index=False)
    comparison_thresholds = {}
    for label in ["dummy_prior", "logistic_balanced"]:
        c = threshold_curve(y.iloc[va], models[label].predict_proba(x.iloc[va])[:, 1])
        chosen = c.sort_values(
            [
                "proxy_penalty_per_record",
                "false_negative",
                "false_positive",
                "threshold",
            ],
            ascending=[True, True, True, False],
        ).iloc[0]
        comparison_thresholds[label] = float(chosen.threshold)
    comparison_thresholds["selected"] = threshold
    protocol = {
        "comparison_thresholds": comparison_thresholds,
        "seed": SEED,
        "selected_model": selected,
        "features": FEATURES,
        "threshold": threshold,
        "fn_penalty": FN_PENALTY,
        "fp_penalty": FP_PENALTY,
        "fit_partition": "train only; no refit on validation",
        "model_selection": "highest validation average precision; ties retain earlier candidate order",
        "split_manifest_sha256": hashlib.sha256(
            (out / "split_manifest.csv").read_bytes()
        ).hexdigest(),
        "raw_sha256": audit["raw_sha256"],
        "train_ids": ids.iloc[tr].tolist(),
        "validation_ids": ids.iloc[va].tolist(),
        "test_ids": ids.iloc[parts["test"]].tolist(),
    }
    protocol_text = json.dumps(protocol, sort_keys=True, indent=2)
    protocol_sha = hashlib.sha256(protocol_text.encode()).hexdigest()
    (art / "frozen_protocol.json").write_text(protocol_text)
    joblib.dump(pipe, art / "model.joblib")
    joblib.dump(models["logistic_balanced"], art / "logistic_baseline.joblib")
    joblib.dump(dummy, art / "dummy_baseline.joblib")
    minimum = {c: int(x.iloc[tr][c].min()) for c in NUMERIC}
    maximum = {c: int(x.iloc[tr][c].max()) for c in NUMERIC}
    medians = pipe["preprocessor"].named_transformers_["numeric"]["imputer"].statistics_
    np.testing.assert_allclose(
        medians, x.iloc[tr][NUMERIC].median().to_numpy(), rtol=0, atol=0
    )
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "joblib",
        "fastapi",
        "pydantic",
        "uvicorn",
        "httpx",
        "pytest",
    ]
    meta = {
        "student": "Jaimin Ashokkumar Purohit",
        "student_id": "2025EM1200262",
        "model": selected,
        "threshold": threshold,
        "score_semantics": "uncalibrated positive-class model score; not a calibrated churn probability",
        "model_sha256": hashlib.sha256((art / "model.joblib").read_bytes()).hexdigest(),
        "protocol_sha256": protocol_sha,
        "features": FEATURES,
        "training_rows": len(tr),
        "training_positive_rows": int(y.iloc[tr].sum()),
        "training_numeric_medians": {c: float(v) for c, v in zip(NUMERIC, medians)},
        "training_min": minimum,
        "training_max": maximum,
        "training_categories": {
            c: sorted(x.iloc[tr][c].unique().tolist()) for c in CATEGORICAL
        },
        "environment": {
            "Python": platform.python_version(),
            **{p: importlib.metadata.version(p) for p in packages},
        },
        "artifact_policy": "Load only generated trusted artifacts. Hash checks detect inconsistency, not authenticity.",
    }
    meta["model_version"] = "churn-" + meta["model_sha256"][:12]
    (art / "metadata.json").write_text(json.dumps(meta, indent=2))
    # A label-free monitoring reference, fitted only on training rows.
    x.iloc[tr].to_csv(art / "training_reference.csv", index=False)
    print(
        json.dumps(
            {
                "selected_model": selected,
                "threshold": threshold,
                "validation_proxy_penalty": row.proxy_penalty_per_record,
                "data_audit": audit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
