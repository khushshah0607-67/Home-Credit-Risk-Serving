from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic_settings import BaseSettings, SettingsConfigDict

from hc_serving.adapter import HomeCreditEnsembleAdapter
from hc_serving.schemas import HealthResponse, PredictRequest, PredictResponse


class Settings(BaseSettings):
    model_bundle_dir: Path = Path("artifacts/hc_risk")
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    app.state.adapter = HomeCreditEnsembleAdapter(settings.model_bundle_dir)
    yield


app = FastAPI(
    title="Home Credit Default Risk API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    adapter: HomeCreditEnsembleAdapter = app.state.adapter
    return HealthResponse(
        status="ok",
        model_version=adapter.version,
        n_folds=len(adapter.models),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    adapter: HomeCreditEnsembleAdapter = app.state.adapter

    try:
        probs = adapter.predict_proba_batch(payload.records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    prob_list = [float(p) for p in probs]
    decisions = [int(p >= adapter.threshold) for p in prob_list]

    return PredictResponse(
        model_version=adapter.version,
        threshold=adapter.threshold,
        probabilities=prob_list,
        decisions=decisions,
    )
