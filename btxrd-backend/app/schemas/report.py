"""Pydantic schemas for report generation."""

from pydantic import BaseModel
from typing import Optional


class ReportRequest(BaseModel):
    image_id: str
    analysis: dict  # full inference result
    case_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_age: Optional[int] = None
    clinical_indication: Optional[str] = None


class ReportResponse(BaseModel):
    report: str
    pdf_url: Optional[str] = None
