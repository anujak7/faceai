from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class SkinParameters(BaseModel):
    hydration_level: int
    sebum_production: int
    inflammation_index: int
    skin_sensitivity: int
    texture_uniformity: int
    barrier_integrity: int
    pigmentation_index: int
    pore_density: int
    overall_skin_score: int

class PredictionResponse(BaseModel):
    disease: str
    confidence: float
    severity: str
    recommendations: List[str]
    skin_parameters: SkinParameters
    inference_time: float
