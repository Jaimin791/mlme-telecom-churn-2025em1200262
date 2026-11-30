"""Ingestion and profile-group-disjoint stratified splitting.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from src.config import (
    ROOT,
    SEED,
    RAW_SHA256,
    COLUMN_MAP,
    TARIFF_MAP,
    FEATURES,
    EXCLUDED,
)


def load_data(path=None):
    p = Path(path or ROOT / "data/Customer_Churn.csv")
    if hashlib.sha256(p.read_bytes()).hexdigest() != RAW_SHA256:
        raise ValueError("Raw dataset checksum differs from the reviewed UCI release.")
    raw = pd.read_csv(p)
    assert raw.shape == (3150, 14) and set(raw.Churn.unique()) == {0, 1}
    assert raw.isna().sum().sum() == 0
    x = raw[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()
    x["tariff_plan"] = x.tariff_plan.map(TARIFF_MAP)
    assert x.tariff_plan.notna().all()
    x = x[FEATURES]
    y = raw.Churn.astype(int)
    ids = pd.Series([f"uci563-{i:04d}" for i in range(len(raw))], name="record_id")
    # No target is included in this deterministic identity key. Identical predictors stay together,
    # even when their labels disagree. This does not establish actual customer identity.
    groups = pd.Series(
        [
            hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            for row in x.to_dict(orient="records")
        ],
        name="profile_group",
    )
    return raw, x, y, ids, groups


def split_data(x, y, ids, groups):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    preview_groups = set(
        groups.iloc[:2]
    )  # The initial ingestion preview must not enter a holdout.
    for outer_fold, (development, test) in enumerate(outer.split(x, y, groups)):
        if preview_groups.isdisjoint(groups.iloc[test]):
            break
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    for inner_fold, (tr_local, val_local) in enumerate(
        inner.split(x.iloc[development], y.iloc[development], groups.iloc[development])
    ):
        if preview_groups.isdisjoint(groups.iloc[development[val_local]]):
            break
    train, validation = development[tr_local], development[val_local]
    parts = {"train": train, "validation": validation, "test": test}
    assert set(train) | set(validation) | set(test) == set(range(len(x)))
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert set(parts[a]).isdisjoint(parts[b])
        assert set(groups.iloc[parts[a]]).isdisjoint(groups.iloc[parts[b]])
    manifest = pd.concat(
        [
            pd.DataFrame(
                {
                    "record_id": ids.iloc[idx].to_numpy(),
                    "row_index": idx,
                    "profile_group": groups.iloc[idx].to_numpy(),
                    "partition": name,
                    "label": y.iloc[idx].to_numpy(),
                }
            )
            for name, idx in parts.items()
        ],
        ignore_index=True,
    )
    assert preview_groups.issubset(set(groups.iloc[train]))
    manifest.attrs.update(outer_fold=int(outer_fold), inner_fold=int(inner_fold))
    return parts, manifest


def save_split(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    raw, x, y, ids, groups = load_data()
    parts, manifest = split_data(x, y, ids, groups)
    manifest.to_csv(out / "split_manifest.csv", index=False)
    overview = {
        "rows": len(raw),
        "raw_columns": len(raw.columns),
        "positive_rows": int(y.sum()),
        "prevalence": float(y.mean()),
        "raw_missing_cells": int(raw.isna().sum().sum()),
        "exact_raw_duplicate_rows": int(raw.duplicated().sum()),
        "unique_predictor_profiles": int(groups.nunique()),
        "duplicate_predictor_rows": int(groups.duplicated().sum()),
        "profile_label_conflicts": int(
            pd.DataFrame({"g": groups, "y": y}).groupby("g").y.nunique().gt(1).sum()
        ),
        "preview_row_indices": [0, 1],
        "preview_profiles_assigned_to_train": True,
        "selected_outer_fold": manifest.attrs["outer_fold"],
        "selected_inner_fold": manifest.attrs["inner_fold"],
        "features": FEATURES,
        "excluded": EXCLUDED,
        "raw_sha256": RAW_SHA256,
        "split_counts": {
            name: {
                "rows": len(idx),
                "positive": int(y.iloc[idx].sum()),
                "negative": int((y.iloc[idx] == 0).sum()),
                "groups": int(groups.iloc[idx].nunique()),
            }
            for name, idx in parts.items()
        },
    }
    (out / "data_audit.json").write_text(json.dumps(overview, indent=2))
    return raw, x, y, ids, groups, parts, manifest, overview
