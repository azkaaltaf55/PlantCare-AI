"""Pydantic request and response schemas for PlantCare AI."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DiseaseRecord(BaseModel):
    id: str
    label: str
    display_name: str
    crop: str
    is_healthy: bool
    category: str
    pathogen: str
    severity: str
    summary: str
    symptoms: list[str]
    symptom_keywords: list[str]
    causes: str
    organic_treatment: list[str]
    conventional_treatment: list[str]
    prevention: list[str]
    recovery_note: str


class PredictionItemSchema(BaseModel):
    rank: int
    label: str
    disease_id: str | None = None
    display_name: str
    crop: str | None = None
    category: str | None = None
    confidence: float
    confidence_percent: float


class ImagePredictionResponse(BaseModel):
    analysis_type: Literal["ml_image_classification"] = "ml_image_classification"
    disclaimer: str
    model_info: dict
    inference_time_ms: float
    image_dimensions: dict[str, int]
    top_prediction: PredictionItemSchema
    top_k_predictions: list[PredictionItemSchema]
    confidence_level: Literal["high", "moderate", "low"]
    uncertainty_warning: str | None = None
    disease_details: DiseaseRecord | None = None


class SymptomAnalysisRequest(BaseModel):
    symptoms: str = Field(
        ...,
        min_length=4,
        max_length=1500,
        description="Natural language description of plant leaf/stem/fruit symptoms.",
    )
    crop: str | None = Field(
        default=None,
        description="Optional crop filter (e.g., Tomato, Potato, Apple, Corn (Maize)).",
    )
    top_k: int = Field(default=5, ge=1, le=10)


class SymptomMatchItem(BaseModel):
    rank: int
    similarity_score: float
    similarity_percent: float
    matched_terms: list[str]
    explanation: str
    crop_match: bool
    disease: DiseaseRecord


class GeminiDiseaseSuggestion(BaseModel):
    name: str
    likelihood: Literal["High", "Moderate", "Low"] | str
    reasoning: str
    in_plantvillage_library: bool = False


class GeminiSymptomAnalysis(BaseModel):
    symptom_summary: str
    possible_diseases: list[GeminiDiseaseSuggestion]
    plant_care_guidance: list[str]
    questions_to_narrow_down: list[str]
    when_to_seek_expert: str


class SymptomAnalysisResponse(BaseModel):
    analysis_type: Literal["nlp_symptom_match"] = "nlp_symptom_match"
    notice: str
    method: str
    external_ai_used: bool
    external_ai_provider: str | None = None
    external_ai_summary: str | None = None
    external_ai_error: str | None = None
    gemini_analysis: GeminiSymptomAnalysis | None = None
    query: str
    detected_crop: str | None = None
    extracted_keywords: list[str]
    matches: list[SymptomMatchItem]
    no_strong_match_warning: str | None = None
