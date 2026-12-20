"""The HTTP service.

Run with:  uvicorn demand_api.app:create_app --factory

Configuration comes from environment variables:
    MODEL_DIR    model directory: version directories plus a `current` pointer, or a
                 plain directory holding model.joblib and metadata.json (default: artifacts)
    DB_PATH      SQLite file for predictions and actuals (default: demand.db)
    ADMIN_TOKEN  enables POST /admin/reload for callers that send it as a bearer token;
                 unset, the endpoint does not exist
"""

from __future__ import annotations

import hmac
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from demand_api import artifact
from demand_api import model as model_form
from demand_api.features import FEATURES, LEVEL_MIN_HOURS, build_row
from demand_api.metrics import Metrics
from demand_api.schemas import (
    ActualsRequest,
    ActualsResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    DemandLevel,
    Health,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    Readiness,
)
from demand_api.store import PredictionRecord, Store

logger = logging.getLogger("demand_api")


@dataclass
class State:
    store: Store
    metrics: Metrics
    model: artifact.LoadedModel | None = None
    model_error: str | None = None


def _load_model(model_dir: Path) -> tuple[artifact.LoadedModel | None, str | None]:
    """Load the artifact, or return the reason it cannot be used.

    A bad artifact must not stop the process: the service stays up, reports
    not-ready, and keeps accepting actuals.
    """
    try:
        model = artifact.load(model_dir)
    except artifact.ArtifactError as exc:
        return None, str(exc)
    except Exception as exc:  # e.g. a pickle written by an incompatible library version
        return None, f"model in {model_dir} failed to load: {type(exc).__name__}: {exc}"
    if model.metadata.get("features") != FEATURES:
        return None, "model was trained on a different feature list than this code builds"
    if model.metadata.get("model_inputs") != model_form.MODEL_INPUTS:
        return None, "model was trained with different inputs or target form than this code uses"
    if not isinstance(model.metadata.get("fallback_level"), int | float):
        return None, "model metadata has no fallback_level"
    return model, None


def _demand_level(state: State, timestamp: datetime, fallback: float) -> DemandLevel:
    mean, count = state.store.level_stats(timestamp)
    if mean is not None and count >= LEVEL_MIN_HOURS:
        return DemandLevel(value=mean, source="observed", hours_observed=count)
    return DemandLevel(value=fallback, source="fallback", hours_observed=count)


def _predict(state: State, requests: list[PredictRequest]) -> list[PredictResponse]:
    model = state.model
    if model is None:
        raise HTTPException(status_code=503, detail=f"model unavailable: {state.model_error}")

    fallback = float(model.metadata["fallback_level"])
    levels: dict[datetime, DemandLevel] = {}
    rows = []
    for req in requests:
        if req.timestamp not in levels:
            levels[req.timestamp] = _demand_level(state, req.timestamp, fallback)
        rows.append(
            build_row(
                req.timestamp,
                is_holiday=req.is_holiday,
                weather=req.weather,
                temp_c=req.temp_c,
                feels_like_c=req.feels_like_c,
                humidity_pct=req.humidity_pct,
                wind_kmh=req.wind_kmh,
                recent_level=levels[req.timestamp].value,
            )
        )

    predicted = model_form.predict(model.estimator, pd.DataFrame(rows, columns=FEATURES))

    responses = []
    records = []
    for req, row, value in zip(requests, rows, predicted, strict=True):
        level = levels[req.timestamp]
        request_id = uuid.uuid4().hex
        responses.append(
            PredictResponse(
                request_id=request_id,
                timestamp=req.timestamp,
                predicted_rentals=float(value),
                model_version=model.version,
                demand_level=level,
            )
        )
        records.append(
            PredictionRecord(
                request_id=request_id,
                timestamp=req.timestamp,
                model_version=model.version,
                features=row,
                prediction=float(value),
                level_source=level.source,
            )
        )
    # Logged before the response is sent: a prediction the caller received
    # but the monitoring job cannot see would be worse than a failed request.
    state.store.log_predictions(records)

    for response in responses:
        state.metrics.prediction_value.observe(response.predicted_rentals)
        if response.demand_level.source == "fallback":
            state.metrics.fallback_predictions.inc()
    return responses


def create_app(
    model_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    admin_token: str | None = None,
) -> FastAPI:
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", "artifacts"))
    db_path = Path(db_path or os.environ.get("DB_PATH", "demand.db"))
    admin_token = admin_token or os.environ.get("ADMIN_TOKEN") or None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = State(store=Store(db_path), metrics=Metrics())
        state.model, state.model_error = _load_model(model_dir)
        if state.model is None:
            logger.error("starting without a model: %s", state.model_error)
        else:
            logger.info("loaded model %s from %s", state.model.version, model_dir)
        app.state.demand = state
        try:
            yield
        finally:
            state.store.close()

    app = FastAPI(
        title="Bike demand API",
        description="Hourly bike-rental demand predictions with logged features "
        "and delayed ground truth.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def state_of(request: Request) -> State:
        return request.app.state.demand

    @app.middleware("http")
    async def record_request(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            # Label with the route template, not the raw path, so arbitrary
            # URLs cannot create unbounded label values.
            route = request.scope.get("route")
            label = getattr(route, "path", "unmatched")
            metrics = state_of(request).metrics
            metrics.requests.labels(request.method, label, str(status)).inc()
            metrics.latency.labels(request.method, label).observe(time.perf_counter() - started)

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        return _predict(state_of(request), [body])[0]

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(body: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        return BatchPredictResponse(predictions=_predict(state_of(request), body.items))

    @app.post("/actuals", response_model=ActualsResponse)
    def actuals(body: ActualsRequest, request: Request) -> ActualsResponse:
        state = state_of(request)
        stored = state.store.upsert_actuals((item.timestamp, item.rentals) for item in body.items)
        state.metrics.actuals_received.inc(stored)
        return ActualsResponse(stored=stored)

    @app.get("/health", response_model=Health)
    def health() -> Health:
        """Liveness: the process is up. Says nothing about the model."""
        return Health(status="ok")

    @app.get("/ready", response_model=Readiness, responses={503: {"model": Readiness}})
    def ready(request: Request):
        """Readiness: the model passed its checksum and the store answers."""
        state = state_of(request)
        reason = state.model_error
        if state.model is not None:
            try:
                state.store.ping()
            except Exception as exc:
                reason = f"store unavailable: {exc}"
        if reason is not None:
            body = Readiness(status="unavailable", reason=reason)
            return JSONResponse(status_code=503, content=body.model_dump())
        return Readiness(status="ready", model_version=state.model.version)

    @app.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        state = state_of(request)
        if state.model is None:
            raise HTTPException(status_code=503, detail=f"model unavailable: {state.model_error}")
        return ModelInfo(model_version=state.model.version, metadata=state.model.metadata)

    if admin_token:

        @app.post("/admin/reload", include_in_schema=False)
        def reload(request: Request, authorization: str = Header(default="")) -> dict:
            """Load the model `current` points to now and swap it in.

            The new model is loaded and checked completely before the swap, and
            the swap is one assignment, so every request sees either the old or
            the new model. If the new one fails its checks, the old one keeps
            serving and /ready does not change.
            """
            if not hmac.compare_digest(authorization.encode(), f"Bearer {admin_token}".encode()):
                raise HTTPException(status_code=401, detail="missing or wrong admin token")
            state = state_of(request)
            previous = state.model.version if state.model else None
            loaded, error = _load_model(model_dir)
            if loaded is None:
                refused = artifact.current_version(model_dir)
                if previous and refused and refused != previous:
                    # Do not leave the pointer on a version this service refused: the
                    # next restart would load it and come up not ready.
                    try:
                        artifact.rollback(model_dir)
                        if artifact.current_version(model_dir) != previous:
                            artifact.point_current(model_dir, previous)
                        error = f"{error}; current restored to {previous}"
                    except artifact.ArtifactError as exc:
                        error = f"{error}; current not restored: {exc}"
                raise HTTPException(status_code=409, detail=f"reload refused: {error}")
            state.model, state.model_error = loaded, None
            logger.info("reloaded model %s (was %s)", loaded.version, previous)
            return {"model_version": loaded.version, "previous_version": previous}

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        payload = generate_latest(state_of(request).metrics.registry)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    return app
