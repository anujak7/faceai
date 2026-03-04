from pydantic import BaseModel
from typing import List

class PredictionResponse(BaseModel):
    disease: str
    confidence: float
    age_group: str
    gender: str
    severity: str
    recommendations: List[str]
    inference_time: float
