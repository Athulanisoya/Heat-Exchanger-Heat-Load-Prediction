"""FastAPI transport layer. Start with uvicorn apps.api.main:app."""

from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from heat_exchanger.contracts.schemas import (
    Algorithm,
    Scenario,
    PredictionRequest,
    PredictionResponse,
)
from heat_exchanger.inference.service import InferenceService, ArtifactError
from heat_exchanger.reporting.dataset import summary, distributions

logger = logging.getLogger("heat_exchanger")
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass
class Settings:
    artifact_dir: Path
    api_key: str

    @classmethod
    def from_env(cls):
        return cls(Path(os.getenv("ARTIFACT_DIR", "artifacts/legacy-v1")), os.getenv("API_KEY", ""))


def create_app(settings=None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = None
        if settings.api_key:
            try:
                app.state.service = InferenceService(settings.artifact_dir)
            except Exception:
                logger.error("Artifact startup validation failed")
        else:
            logger.error("API_KEY must be configured")
        yield
        app.state.service = None

    app = FastAPI(title="Heat Exchanger ML", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = str(uuid4())
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse(
                status_code=500,
                content={
                    "error": {"code": "internal_error", "message": "An unexpected error occurred"},
                    "request_id": request.state.request_id,
                },
            )
        response.headers["X-Request-ID"] = request.state.request_id
        service = getattr(app.state, "service", None)
        logger.info(
            json.dumps(
                {
                    "request_id": request.state.request_id,
                    "path": request.url.path,
                    "status": response.status_code,
                    "latency_ms": round((perf_counter() - started) * 1000, 2),
                    "bundle_version": service.version if service else None,
                    "scenario": getattr(request.state, "scenario", None),
                    "algorithm": getattr(request.state, "algorithm", None),
                }
            )
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo invalid inputs (including NaN or credentials) into JSON errors.
        details = [
            {"location": list(e["loc"]), "message": e["msg"], "type": e["type"]}
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {"code": "validation_error", "details": details},
                "request_id": request.state.request_id,
            },
        )

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {"code": str(exc.status_code), "message": exc.detail},
                "request_id": request.state.request_id,
            },
        )

    @app.exception_handler(ArtifactError)
    async def artifact_error(request, exc):
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "code": "artifact_unavailable",
                    "message": "Model artifacts are unavailable",
                },
                "request_id": request.state.request_id,
            },
        )

    def authenticate(key: str | None = Security(key_header)):
        if not settings.api_key:
            raise HTTPException(503, "Service is not configured")
        if not key or not hmac.compare_digest(key.encode(), settings.api_key.encode()):
            raise HTTPException(401, "Invalid API key")

    def service():
        result = getattr(app.state, "service", None)
        if result is None:
            raise HTTPException(503, "Model artifacts are unavailable")
        return result

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready(svc=Depends(service)):
        return {"status": "ready", "bundle_version": svc.version}

    auth = [Depends(authenticate)]

    @app.get("/api/v1/catalog", dependencies=auth)
    def catalog(svc=Depends(service)):
        return svc.catalog()

    @app.post("/api/v1/predictions", response_model=PredictionResponse, dependencies=auth)
    def predict(payload: PredictionRequest, request: Request, svc=Depends(service)):
        request.state.scenario = payload.scenario.value
        request.state.algorithm = payload.algorithm.value
        try:
            result = svc.predict(
                payload.scenario.value, payload.algorithm.value, payload.inputs.model_dump()
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**result, "request_id": request.state.request_id}

    @app.get("/api/v1/samples", dependencies=auth)
    def samples(
        scenario: Scenario, seed: int | None = Query(None, ge=0, le=2**32 - 1), svc=Depends(service)
    ):
        return svc.sample(scenario.value, seed)

    @app.get("/api/v1/models/metrics", dependencies=auth)
    def metrics(svc=Depends(service)):
        return {"bundle_version": svc.version, "records": svc.metrics}

    @app.get("/api/v1/models/evaluation", dependencies=auth)
    def evaluation(scenario: Scenario, algorithm: Algorithm, svc=Depends(service)):
        return svc.evaluation(scenario.value, algorithm.value)

    @app.get("/api/v1/dataset/summary", dependencies=auth)
    def dataset_summary(svc=Depends(service)):
        return summary(svc)

    @app.get("/api/v1/dataset/rows", dependencies=auth)
    def rows(
        offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100), svc=Depends(service)
    ):
        return {
            "bundle_version": svc.version,
            "total": len(svc.data),
            "rows": svc.data.iloc[offset : offset + limit].to_dict(orient="records"),
        }

    @app.get("/api/v1/dataset/distributions", dependencies=auth)
    def dataset_distributions(svc=Depends(service)):
        return distributions(svc)

    return app


app = create_app()
