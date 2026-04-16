"""
BTXRD Backend – Application Configuration
All paths are configurable via environment variables for deployment flexibility.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import List, Optional


def _parse_csv_env(var_name: str, default: List[str]) -> List[str]:
    raw = os.getenv(var_name)
    if not raw:
        return default
    values = [item.strip() for item in raw.split(",")]
    return [item for item in values if item]


def _get_model_dir() -> str:
    """Resolve model directory - check multiple locations."""
    env_model_dir = os.getenv("MODEL_DIR")
    if env_model_dir:
        return env_model_dir
    
    # Check relative paths from this config file
    config_dir = Path(__file__).parent.parent.parent  # d:\deployment
    default_locations = [
        config_dir / "models",  # d:\deployment\models (primary)
        Path("../models"),      # relative from btxrd-backend
        Path("./models"),       # current directory
    ]
    
    for loc in default_locations:
        if loc.exists():
            return str(loc.resolve())
    
    # Default fallback
    return str((config_dir / "models").resolve())


class Settings(BaseSettings):
    # ── Model Directory ────────────────────────────────────────────────────
    # Base directory for all model files (.pth, .onnx, .trt, .gguf)
    model_dir: str = _get_model_dir()

    # ── Model Files (relative to MODEL_DIR) ───────────────────────────────
    # ONNX models are preferred for speed and Jetson compatibility
    classify_model_file: str = os.getenv("CLASSIFY_MODEL_FILE", "classification_student.onnx")
    segment_model_file: str = os.getenv("SEGMENT_MODEL_FILE", "segmentation_student.onnx")

    # ── Groq API Configuration ────────────────────────────────────────────
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")

    # ── Upload Directory ───────────────────────────────────────────────────
    upload_dir: Optional[str] = os.getenv("UPLOAD_DIR", None)

    # ── Server ────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    cors_origins: List[str] = _parse_csv_env(
        "CORS_ORIGINS",
        ["http://localhost:3000", "http://127.0.0.1:3000"],
    )
    cors_origin_regex: Optional[str] = os.getenv(
        "CORS_ORIGIN_REGEX",
        r"^https?://(localhost|127\.0\.0\.1|(\d{1,3}\.){3}\d{1,3})(:\d+)?$",
    )
    max_upload_size_mb: int = 20

    # ── Inference ─────────────────────────────────────────────────────────
    cls_image_size: int = 384
    seg_image_size: int = 224
    seg_threshold: float = 0.5

    class Config:
        # Look for .env in btxrd-backend directory (where this project is)
        env_file = str(Path(__file__).parent.parent / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"

    @property
    def cls_checkpoint(self) -> str:
        """Path to classification model checkpoint."""
        return str(Path(self.model_dir) / self.classify_model_file)

    @property
    def seg_checkpoint(self) -> str:
        """Path to segmentation model checkpoint."""
        return str(Path(self.model_dir) / self.segment_model_file)

    @property
    def resolved_upload_dir(self) -> str:
        """Resolve upload directory - uses env var or falls back to default."""
        if self.upload_dir and str(self.upload_dir):
            return str(self.upload_dir)
        return str(Path(__file__).resolve().parents[2] / "uploads")


@lru_cache()
def get_settings() -> Settings:
    return Settings()
