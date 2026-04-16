"""
BTXRD Backend – FastAPI Application Entry Point
"""

import sys
import os
from pathlib import Path

# Add btxrd-backend directory to Python path to allow app.* imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment variables from .env file (one level up from app/)
from dotenv import load_dotenv
env_path = Path(__file__).parent.parent / ".env"
print(f"📂 Looking for .env at: {env_path}")
print(f"   .env exists: {env_path.exists()}")
load_dotenv(str(env_path))
print(f"✅ .env loaded from {env_path}\n")

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from typing import Optional

from app.config import get_settings
from app.services.classification_service import ClassificationService
from app.services.segmentation_service import SegmentationService
from app.api import upload, inference, chat, report


# ── Shared singletons (loaded once at startup) ────────────────────────────
cls_service: Optional[ClassificationService] = None
seg_service: Optional[SegmentationService] = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load heavy ML models once on startup, release on shutdown."""
    global cls_service, seg_service
    settings = get_settings()

    # Debug: Check if Groq API key is loaded
    has_api_key = bool(settings.groq_api_key and settings.groq_api_key != "")
    api_key_preview = settings.groq_api_key[:10] if settings.groq_api_key else "N/A"
    print(f"🔑 Groq API Key loaded: {has_api_key}, preview: {api_key_preview}")

    print("⏳  Loading classification model …")
    cls_service = ClassificationService(settings)
    print("⏳  Loading segmentation model …")
    seg_service = SegmentationService(settings)
    print("✅  Models loaded and ready.\n")

    # Ensure upload & output dirs exist
    os.makedirs(settings.resolved_upload_dir, exist_ok=True)
    os.makedirs(os.path.join(settings.resolved_upload_dir, "results"), exist_ok=True)

    yield  # ← app runs here

    # Cleanup
    cls_service = None
    seg_service = None
    print("🛑  Models unloaded.")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="BTXRD – Bone Tumor X-Ray Detection API",
        description="Classification, segmentation, Grad-CAM, chat, and report generation for bone tumor X-rays.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ────────────────────────────────────────────────────────────
    app.include_router(upload.router, prefix="/api", tags=["Upload"])
    app.include_router(inference.router, prefix="/api", tags=["Inference"])
    app.include_router(chat.router, prefix="/api", tags=["Chat"])
    app.include_router(report.router, prefix="/api", tags=["Report"])

    # ── Config endpoints ────────────────────────────────────────────────────
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {
            "status": "ok",
            "models_loaded": cls_service is not None and seg_service is not None,
        }

    @app.get("/api/groq-config")
    async def groq_config():
        """Serve Groq API key to frontend for direct API calls"""
        api_key = settings.groq_api_key or ""
        print(f"📡 /api/groq-config called. API key present: {bool(api_key)}, starts with: {api_key[:10] if api_key else 'N/A'}")
        return {"api_key": api_key}

    # ── Serve uploaded/generated files ─────────────────────────────────────
    os.makedirs(settings.resolved_upload_dir, exist_ok=True)
    app.mount(
        "/files",
        StaticFiles(directory=settings.resolved_upload_dir),
        name="files",
    )

    # ── Serve frontend (Lite version) ──────────────────────────────────────
    # Mount the lightweight frontend that works on Jetson Nano (no Node.js needed)
    frontend_dir = os.path.join(os.path.dirname(__file__), "..", "..", "btxrd-frontend-lite")
    if os.path.isdir(frontend_dir):
        app.mount(
            "/",
            StaticFiles(directory=frontend_dir, html=True),
            name="frontend",
        )
        print(f"📁 Frontend mounted from: {frontend_dir}")
    else:
        print(f"⚠️  Frontend directory not found: {frontend_dir}")

    @app.get("/health")
    async def health():
        return {"status": "ok", "models_loaded": cls_service is not None}

    return app


app = create_app()
