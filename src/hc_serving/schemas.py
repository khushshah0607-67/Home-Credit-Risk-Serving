from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ..., 
        min_length=1,
        description="Batch of engineered feature dictionaries for scoring."
    )

class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    probabilities: list[float]
    decisions: list[int]

class HealthResponse(BaseModel):
    status: str
    model_version: str
    n_folds: int