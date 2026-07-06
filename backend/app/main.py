import logging
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pythonjsonlogger import jsonlogger

from backend.app.schemas import (
    BatchPredictionRequest,
    HealthResponse,
    PredictionResponse,
    PropertyRequest,
)
from backend.app.services import ModelNotReadyError, PricePredictionService
from backend.app.settings import settings


def configure_logging() -> None:
    logger = logging.getLogger()
    logger.setLevel(settings.log_level)
    handler = logging.StreamHandler()
    handler.setFormatter(jsonlogger.JsonFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.handlers = [handler]


configure_logging()
logger = logging.getLogger(__name__)

REQUEST_COUNTER = Counter("real_estate_api_requests_total", "Total API requests", ["method", "path"])
ERROR_COUNTER = Counter("real_estate_api_errors_total", "Total API errors", ["path"])
REQUEST_LATENCY = Histogram("real_estate_api_request_latency_seconds", "API request latency")
PREDICTION_COUNTER = Counter("real_estate_predictions_total", "Total predictions made")

app = FastAPI(title=settings.app_name, version=settings.app_version)
prediction_service = PricePredictionService(settings.model_path)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    started = time.perf_counter()
    REQUEST_COUNTER.labels(method=request.method, path=request.url.path).inc()
    try:
        response = await call_next(request)
    except Exception:
        ERROR_COUNTER.labels(path=request.url.path).inc()
        raise
    finally:
        REQUEST_LATENCY.observe(time.perf_counter() - started)
    return response


@app.on_event("startup")
async def startup_event() -> None:
    try:
        prediction_service.load()
        logger.info("Model loaded successfully", extra={"model_path": str(settings.model_path)})
    except ModelNotReadyError as exc:
        logger.warning(str(exc))


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        model_loaded=prediction_service.is_loaded,
    )


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_price(request: PropertyRequest) -> PredictionResponse:
    try:
        PREDICTION_COUNTER.inc()
        return prediction_service.predict(request)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


@app.post("/api/v1/batch", response_model=list[PredictionResponse])
async def batch_predict(request: BatchPredictionRequest) -> list[PredictionResponse]:
    return [prediction_service.predict(item) for item in request.properties]


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)