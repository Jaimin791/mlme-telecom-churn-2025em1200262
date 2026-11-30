"""Local FastAPI inference service. Jaimin Ashokkumar Purohit, 2025EM1200262."""

from pathlib import Path
from contextlib import asynccontextmanager
from collections import Counter, deque
import os, time, logging, json, threading
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from src.config import ROOT
from serving.predictor import Predictor
from serving.schemas import PredictRequest, BatchRequest, Prediction

logger = logging.getLogger("churn_service")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
logger.propagate = False


def create_app(artifact_dir=None):
    directory = Path(
        artifact_dir or os.environ.get("MLME_ARTIFACT_DIR", ROOT / "artifacts")
    )

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = None
        try:
            app.state.predictor = Predictor(directory)
        except Exception:
            logger.exception("Model startup failed")
        yield

    app = FastAPI(title="Customer Churn Scoring", version="1.0.0", lifespan=lifespan)
    lock = threading.Lock()
    latencies = deque(maxlen=1000)
    counts = Counter()

    @app.middleware("http")
    async def observe(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            with lock:
                latencies.append(elapsed)
                counts[str(status)] += 1
            logger.info(
                json.dumps(
                    {"path": request.url.path, "status": status, "latency_ms": elapsed}
                )
            )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo customer feature values or non-finite numbers in error responses.
        errors = [
            {
                "location": [str(x) for x in e["loc"]],
                "type": e["type"],
                "message": e["msg"],
            }
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422, content={"error": "invalid_payload", "details": errors}
        )

    def ready():
        p = getattr(app.state, "predictor", None)
        if p is None:
            raise HTTPException(
                status_code=503,
                detail={"error": "model_unavailable", "retryable": True},
            )
        return p

    @app.get("/health")
    def health():
        p = ready()
        return {"status": "ready", "model_version": p.metadata["model_version"]}

    @app.get("/metrics")
    def metrics():
        with lock:
            times = list(latencies)
            status = dict(counts)
        return {
            "latency_window_limit": 1000,
            "observed_requests": sum(status.values()),
            "status_counts": status,
            "latency_ms": {
                key: float(value)
                for key, value in zip(
                    ["p50", "p95", "p99"], np.percentile(times, [50, 95, 99])
                )
            }
            if times
            else {},
        }

    def score(records):
        p = ready()
        try:
            return p.score(records)
        except Exception:
            logger.exception("Scoring failed")
            app.state.predictor = None  # Fail closed until a supervised process restart reloads trusted artifacts.
            raise HTTPException(
                status_code=503,
                detail={"error": "scoring_unavailable", "retryable": True},
            )

    @app.post("/predict", response_model=Prediction)
    def predict(payload: PredictRequest):
        return score([payload])[0]

    @app.post("/predict-batch", response_model=list[Prediction])
    def predict_batch(payload: BatchRequest):
        return score(payload.records)

    return app


app = create_app()
