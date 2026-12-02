"""Schema, artifact, prediction and failure regression checks.
Jaimin Ashokkumar Purohit, 2025EM1200262.
"""

from pathlib import Path
import json, copy, hashlib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from serving.app import create_app
from serving.predictor import Predictor
from src.config import ROOT, FEATURES, NUMERIC
from src.data_pipeline import load_data


@pytest.fixture
def payload():
    return json.loads((ROOT / "reports/test_requests.json").read_text())[0]


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def test_ready_and_contract(client, payload):
    assert client.get("/health").status_code == 200
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["record_id"] == payload["record_id"] and 0 <= data["risk_score"] <= 1
    assert data["flag_for_retention"] == (data["risk_score"] >= data["threshold"])


def test_inference_matches_all_frozen_test_scores():
    from serving.schemas import PredictRequest

    records = [
        PredictRequest.model_validate(r)
        for r in json.loads((ROOT / "reports/test_requests.json").read_text())
    ]
    oracle = pd.read_csv(ROOT / "reports/test_predictions.csv")
    scored = Predictor(ROOT / "artifacts").score(records)
    assert [r.record_id for r in scored] == oracle.record_id.tolist()
    np.testing.assert_allclose(
        [r.risk_score for r in scored], oracle.selected_score, rtol=0, atol=1e-12
    )
    assert [
        int(r.flag_for_retention) for r in scored
    ] == oracle.selected_prediction.tolist()


def test_profile_disjoint_and_preview_train():
    m = pd.read_csv(ROOT / "reports/split_manifest.csv")
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert set(m.loc[m.partition == a, "profile_group"]).isdisjoint(
            m.loc[m.partition == b, "profile_group"]
        )
    assert set(m.loc[m.row_index.isin([0, 1]), "partition"]) == {"train"}


def test_train_only_imputation():
    _, x, _, _, _ = load_data()
    m = pd.read_csv(ROOT / "reports/split_manifest.csv")
    tr = m.loc[m.partition == "train", "row_index"].to_numpy()
    p = Predictor(ROOT / "artifacts").pipeline
    np.testing.assert_array_equal(
        p["preprocessor"].named_transformers_["numeric"]["imputer"].statistics_,
        x.iloc[tr][NUMERIC].median(),
    )


def test_missing_feature_is_imputed(client, payload):
    payload["features"]["seconds_of_use"] = None
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert "missing:seconds_of_use" in r.json()["warnings"]


def test_unseen_category_is_handled(client, payload):
    payload["features"]["tariff_plan"] = "enterprise_future"
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert "unobserved_category:tariff_plan" in r.json()["warnings"]


def test_extreme_accepted_integer_warns(client, payload):
    payload["features"]["seconds_of_use"] = 1_000_000_000
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert "outside_training_range:seconds_of_use" in r.json()["warnings"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("seconds_of_use", -1),
        ("call_failures", True),
        ("call_frequency", "4"),
        ("complaints", 2),
        ("charge_band", 11),
        ("seconds_of_use", 2**31),
    ],
)
def test_malformed_or_out_of_contract(client, payload, field, value):
    payload["features"][field] = value
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_field_rejected(client, payload):
    payload["features"]["churn"] = 1
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_features_rejected(client, payload):
    payload["features"] = {}
    assert client.post("/predict", json=payload).status_code == 422


def test_non_finite_json_rejected_without_internal_error(client, payload):
    text = json.dumps(payload).replace(
        '"seconds_of_use": ' + str(payload["features"]["seconds_of_use"]),
        '"seconds_of_use": NaN',
    )
    r = client.post(
        "/predict", content=text, headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and r.json()["error"] == "invalid_payload"


def test_batch_matches_single_and_duplicate_ids_rejected(client, payload):
    other = copy.deepcopy(payload)
    other["record_id"] = "second-record"
    r = client.post("/predict-batch", json={"records": [payload, other]})
    assert r.status_code == 200 and len(r.json()) == 2
    assert r.json()[0]["risk_score"] == r.json()[1]["risk_score"]
    assert (
        client.post("/predict-batch", json={"records": [payload, payload]}).status_code
        == 422
    )
    assert client.post("/predict-batch", json={"records": []}).status_code == 422
    assert (
        client.post("/predict-batch", json={"records": [payload] * 129}).status_code
        == 422
    )


def test_missing_artifact_is_not_ready(tmp_path, payload):
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=payload).status_code == 503


def test_tampered_artifact_rejected(tmp_path, payload):
    import shutil

    shutil.copytree(ROOT / "artifacts", tmp_path / "artifacts")
    with (tmp_path / "artifacts/model.joblib").open("ab") as f:
        f.write(b"changed")
    with TestClient(create_app(tmp_path / "artifacts")) as c:
        assert c.get("/health").status_code == 503
    # A changed or non-finite threshold in metadata.json must also fail readiness.
    meta = json.loads((ROOT / "artifacts/metadata.json").read_text())
    for i, bad in enumerate([0.01, float("nan"), float("inf"), "0.29", None]):
        d = tmp_path / f"threshold_{i}"
        shutil.copytree(ROOT / "artifacts", d)
        (d / "metadata.json").write_text(json.dumps({**meta, "threshold": bad}))
        with TestClient(create_app(d)) as c:
            assert c.get("/health").status_code == 503
            assert c.post("/predict", json=payload).status_code == 503


def test_scoring_error_returns_clear_503(client, payload, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("controlled failure")

    monkeypatch.setattr(client.app.state.predictor, "score", fail)
    r = client.post("/predict", json=payload)
    assert r.status_code == 503 and r.json()["detail"]["error"] == "scoring_unavailable"
    assert client.get("/health").status_code == 503


def test_metrics_count_validation_errors(client, payload):
    client.post("/predict", json=payload)
    bad = copy.deepcopy(payload)
    bad["features"]["call_failures"] = -1
    client.post("/predict", json=bad)
    m = client.get("/metrics").json()
    assert m["status_counts"]["200"] >= 1 and m["status_counts"]["422"] >= 1
    assert m["latency_ms"]["p50"] >= 0


def test_source_charge_code_ten_is_preserved(client, payload):
    payload["features"]["charge_band"] = 10
    assert client.post("/predict", json=payload).status_code == 200
