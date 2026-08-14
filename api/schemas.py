from __future__ import annotations

from pydantic import BaseModel, Field
from typing import List


class FeatureContributionResponse(BaseModel):
    feature: str
    contribution: float


class GlobalFeatureImportanceResponse(BaseModel):
    feature: str
    importance: float


class LocalExplanationResponse(BaseModel):
    model_version: str
    prediction: int
    probability: float
    explanations: List[FeatureContributionResponse]
    top_positive: List[FeatureContributionResponse]
    top_negative: List[FeatureContributionResponse]


class GlobalExplanationResponse(BaseModel):
    model_version: str
    method: str
    importances: List[GlobalFeatureImportanceResponse]
    top_features: List[GlobalFeatureImportanceResponse]


class PredictionRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10)
    model_version_id: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    ticker: str
    model_version_id: str
    prediction: int
    probability: float | None = None
    dataset_version_id: str
    feature_row_date: str
    timestamp: str
    local_explanation: LocalExplanationResponse | None = None
    global_explanation: GlobalExplanationResponse | None = None