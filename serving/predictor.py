"""Artifact loading and vectorised scoring. Jaimin Ashokkumar Purohit, 2025EM1200262."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import joblib
from src.config import FEATURES, NUMERIC, CATEGORICAL
from serving.schemas import PredictRequest, Prediction


class Predictor:
    def __init__(self, artifact_dir):
        root = Path(artifact_dir)
        self.metadata = json.loads((root / "metadata.json").read_text())
        if self.metadata["features"] != FEATURES:
            raise ValueError("Feature contract mismatch")
        if (
            hashlib.sha256((root / "model.joblib").read_bytes()).hexdigest()
            != self.metadata["model_sha256"]
        ):
            raise ValueError("Artifact checksum mismatch")
        if (
            hashlib.sha256((root / "frozen_protocol.json").read_bytes()).hexdigest()
            != self.metadata["protocol_sha256"]
        ):
            raise ValueError("Frozen protocol mismatch")
        self.pipeline = joblib.load(
            root / "model.joblib"
        )  # Only trusted, locally generated artifacts.

    def score(self, records: list[PredictRequest]):
        frame = pd.DataFrame(
            [r.features.model_dump() for r in records], columns=FEATURES
        ).replace({None: np.nan})
        scores = self.pipeline.predict_proba(frame)[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite model score")
        result = []
        for request, score in zip(records, scores):
            warnings = []
            values = request.features.model_dump()
            for field, value in values.items():
                if value is None:
                    warnings.append("missing:" + field)
                elif (
                    field in NUMERIC
                    and not self.metadata["training_min"][field]
                    <= value
                    <= self.metadata["training_max"][field]
                ):
                    warnings.append("outside_training_range:" + field)
                elif (
                    field in CATEGORICAL
                    and value not in self.metadata["training_categories"][field]
                ):
                    warnings.append("unobserved_category:" + field)
            result.append(
                Prediction(
                    record_id=request.record_id,
                    risk_score=float(score),
                    flag_for_retention=bool(score >= self.metadata["threshold"]),
                    threshold=self.metadata["threshold"],
                    model_version=self.metadata["model_version"],
                    warnings=warnings,
                )
            )
        return result
