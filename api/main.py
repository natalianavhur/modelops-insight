from __future__ import annotations

from fastapi import FastAPI, HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from api.prediction_service import (
    predict_for_ticker,
    ModelNotFoundError,
    ModelNotActiveError,
    InvalidTickerError,
    ArtifactMissingError,
    FeatureRowNotFoundError,
)

app = FastAPI(title="ModelOps Insight API")


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        result = predict_for_ticker(
            ticker=request.ticker,
            model_version_id=request.model_version_id,
        )
        return PredictionResponse(**result.__dict__)

    except InvalidTickerError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ModelNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ModelNotActiveError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except (ArtifactMissingError, FeatureRowNotFoundError) as e:
        raise HTTPException(status_code=500, detail=str(e))