"""
PlantCare AI — FastAPI Backend Server
======================================
Endpoints:
    GET  /api/health              -> Service & ML/NLP readiness status
    GET  /api/diseases            -> Search/filter all 38 PlantVillage diseases
    GET  /api/diseases/stats      -> Dataset & category summary stats
    GET  /api/diseases/{id}       -> Single disease record with care plan
    POST /api/predict/image       -> Real MobileNetV2 ML leaf image prediction
    POST /api/analyze/symptoms    -> Real TF-IDF NLP natural language analysis

If `frontend/dist/` exists (after `npm run build`), FastAPI also serves the
built React SPA cleanly from the same origin!
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.disease_db import DiseaseDatabase
from backend.ml_service import MLService
from backend.nlp_service import NLPSymptomAnalyzer
from backend.schemas import (
    DiseaseRecord,
    ImagePredictionResponse,
    SymptomAnalysisRequest,
    SymptomAnalysisResponse,
)

# Initialize core services (database & lightweight TF-IDF NLP load instantly)
disease_db = DiseaseDatabase(settings.diseases_json_path)
nlp_analyzer = NLPSymptomAnalyzer(settings, disease_db)
ml_service = MLService(settings, disease_db)

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",  # Some Android browsers omit proper MIME on camera picks
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload ML weights softly on startup so first upload is fast;
    # if offline/unavailable, server still boots for Disease Library + NLP!
    try:
        ml_service.warmup()
    except Exception as exc:
        print(f"[PlantCare AI] Warning: ML model not preloaded at startup: {exc}")
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Real ML (MobileNetV2 on 38-class PlantVillage) and NLP "
        "(TF-IDF + Cosine Similarity) API for plant disease detection."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict:
    ml_status = ml_service.get_status()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "ml_model": ml_status,
        "nlp_engine": {
            "method": (
                f"Local TF-IDF + Google Gemini ({settings.gemini_model})"
                if settings.gemini_enabled
                else "TF-IDF (unigram/bigram) + Cosine Similarity"
            ),
            "corpus_documents": len(disease_db.all()),
            "gemini_configured": settings.gemini_enabled,
            "gemini_model": settings.gemini_model if settings.gemini_enabled else None,
            "external_ai_configured": settings.gemini_enabled,
            "external_ai_model": settings.gemini_model if settings.gemini_enabled else None,
        },
        "database": disease_db.stats(),
    }


@app.get("/api/diseases/stats")
def get_disease_stats() -> dict:
    return disease_db.stats()


@app.get("/api/diseases", response_model=list[DiseaseRecord])
def list_diseases(
    q: str | None = Query(default=None, description="Search term"),
    crop: str | None = Query(default=None, description="Filter by crop"),
    category: str | None = Query(default=None, description="Filter by category"),
) -> list[dict]:
    return disease_db.search(query=q, crop=crop, category=category)


@app.get("/api/diseases/{disease_id}", response_model=DiseaseRecord)
def get_disease(disease_id: str) -> dict:
    record = disease_db.get_by_id(disease_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Disease '{disease_id}' not found.")
    return record


@app.post("/api/predict/image", response_model=ImagePredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=10),
) -> dict:
    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{content_type}'. Please upload a JPG, PNG, or WebP leaf image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty. Please choose a leaf photo.")

    if len(image_bytes) > settings.max_image_size_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds {settings.max_image_size_mb} MB limit. Please upload a smaller photo.",
        )

    try:
        return ml_service.predict_image_bytes(image_bytes, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "ML model inference is currently unavailable. Ensure PyTorch, Transformers, "
                "and model weights are installed or downloadable. "
                f"Details: {type(exc).__name__}: {exc}"
            ),
        ) from exc


@app.post("/api/analyze/symptoms", response_model=SymptomAnalysisResponse)
def analyze_symptoms(payload: SymptomAnalysisRequest) -> dict:
    text = payload.symptoms.strip()
    if len(text) < 4:
        raise HTTPException(
            status_code=400,
            detail="Please describe at least a few words about the plant symptoms.",
        )
    return nlp_analyzer.analyze(symptoms=text, crop=payload.crop, top_k=payload.top_k)


# Optional single-server static frontend serving (used after `npm run build`)
if settings.frontend_dist_dir.is_dir():
    assets_dir = settings.frontend_dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "API endpoint not found."}, status_code=404)
        candidate: Path = settings.frontend_dist_dir / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(settings.frontend_dist_dir / "index.html")
