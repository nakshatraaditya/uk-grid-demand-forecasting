from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, RedirectResponse

from griddemand import config
from griddemand.features.build import FEATURE_COLS
from griddemand.features.online import FeatureError, build_forecast_features
from griddemand.models.registry import champion_version, load_champion
from griddemand.serving.schemas import (
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = load_champion()
        app.state.model_version = champion_version()
        logger.info("Loaded champion model version %s", app.state.model_version)
    except Exception:
        logger.exception("Failed to load champion model")
        app.state.model = None
        app.state.model_version = None
    yield


app = FastAPI(
    title="Grid Demand Forecast API",
    description="Day-ahead UK national demand forecasts from the registered champion model",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


def _run_prediction(request: PredictRequest) -> PredictResponse:
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = pd.DataFrame([r.model_dump() for r in request.rows])[FEATURE_COLS]
    preds = app.state.model.predict(features)

    return PredictResponse(
        predictions_mw=[round(float(p), 1) for p in preds],
        n=len(preds),
        model_name=config.MODEL_NAME,
        model_version=str(app.state.model_version),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if app.state.model is not None else "degraded",
        model_loaded=app.state.model is not None,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Score pre-computed feature rows (kept for existing clients; prefer /forecast)."""
    return _run_prediction(request)


@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest) -> ForecastResponse:
    """Forecast from raw inputs: recent observed demand plus a weather forecast.

    Features are computed server-side with the training feature code, so clients
    never re-implement lags, rolling windows or calendar encodings.
    """
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    history = pd.DataFrame([h.model_dump() for h in request.history])
    targets = pd.DataFrame([t.model_dump() for t in request.targets])
    try:
        feats = build_forecast_features(history, targets)
    except FeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    preds = app.state.model.predict(feats[FEATURE_COLS])
    return ForecastResponse(
        forecast=[
            ForecastPoint(ts_utc=ts.to_pydatetime(), demand_mw=round(float(p), 1))
            for ts, p in zip(feats["ts_utc"], preds, strict=True)
        ],
        model_name=config.MODEL_NAME,
        model_version=str(app.state.model_version),
    )


# --- SageMaker container contract: GET /ping (200) + POST /invocations -------
@app.get("/ping", include_in_schema=False)
def ping():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return PlainTextResponse("", status_code=200)


@app.post("/invocations", response_model=PredictResponse, include_in_schema=False)
def invocations(request: PredictRequest) -> PredictResponse:
    return _run_prediction(request)
