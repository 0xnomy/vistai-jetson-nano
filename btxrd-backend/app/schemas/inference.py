"""Pydantic schemas for inference requests / responses."""

from pydantic import BaseModel
from typing import Dict, List, Optional, Any


class InferenceRequest(BaseModel):
    image_id: str
    intent: str = "full"  # "classification" | "segmentation" | "full"


class Top5Item(BaseModel):
    class_: str = None  # Tumor class name
    probability: float = None
    
    class Config:
        populate_by_name = True


class ClassificationResult(BaseModel):
    top_class: str
    confidence: float
    malignancy: str
    probabilities: Dict[str, float]
    top5: List[Dict[str, Any]]  # List of {class: str, probability: float}


class SegmentationResult(BaseModel):
    mask_url: str
    overlay_url: str
    gradcam_url: str
    tumor_coverage: float


class InferenceResponse(BaseModel):
    image_id: str
    classification: Optional[ClassificationResult] = None
    segmentation: Optional[SegmentationResult] = None
    cls_gradcam_url: Optional[str] = None
    original_url: str
