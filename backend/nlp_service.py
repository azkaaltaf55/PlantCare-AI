"""
PlantCare AI — Hybrid NLP Symptom Analysis Engine
==================================================
Combines two transparent, real NLP methods:

1. **Local TF-IDF + Cosine Similarity (`scikit-learn`)**:
   Always runs locally against the 38-class PlantVillage symptom database
   (no API key required, fast, deterministic, explainable).

2. **Google Gemini API (via backend env var `GEMINI_API_KEY`)**:
   When `GEMINI_API_KEY` is configured on the backend, sends the user's natural
   language symptom description + optional crop + top local candidates to the
   official Gemini `generateContent` REST endpoint using the `x-goog-api-key`
   HTTP header (never in the URL, never sent to the frontend) and requests
   strict structured JSON with:
     - plain-English symptom summary
     - ranked possible diseases with likelihood and reasoning
     - basic safe plant care guidance
     - follow-up questions to narrow down the cause
     - guidance on when to consult an agricultural specialist

Honesty & Safety:
- Does NOT claim a custom-trained neural NLP model.
- Explicitly sets `external_ai_used: true` and `external_ai_provider` whenever
  Google Gemini responds.
- Always keeps text-based symptom analysis strictly separate from MobileNetV2
  ML image classification.
- Fails gracefully to local TF-IDF matches with a safe error message if Gemini
  is unreachable, rate-limited, or has an invalid API key. Never leaks keys.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import Settings
from backend.disease_db import DiseaseDatabase

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Structured JSON schema requested from Gemini so responses are predictable
GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "symptom_summary": {"type": "STRING"},
        "possible_diseases": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "likelihood": {"type": "STRING", "enum": ["High", "Moderate", "Low"]},
                    "reasoning": {"type": "STRING"},
                    "in_plantvillage_library": {"type": "BOOLEAN"},
                },
                "required": ["name", "likelihood", "reasoning", "in_plantvillage_library"],
            },
        },
        "plant_care_guidance": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
        "questions_to_narrow_down": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
        "when_to_seek_expert": {"type": "STRING"},
    },
    "required": [
        "symptom_summary",
        "possible_diseases",
        "plant_care_guidance",
        "questions_to_narrow_down",
        "when_to_seek_expert",
    ],
}

# Lightweight domain synonym expansion so everyday descriptions match
# agricultural terminology cleanly (e.g., "yellowing" -> "yellow chlorosis").
DOMAIN_SYNONYMS: dict[str, str] = {
    "yellowing": "yellow chlorosis",
    "yellowed": "yellow chlorosis",
    "powder": "powdery white dust mildew",
    "dust": "powdery white dust mildew",
    "dusty": "powdery white dust mildew",
    "flour": "powdery white coating mildew",
    "fuzz": "fuzzy mold velvety",
    "fuzzy": "fuzzy mold velvety",
    "web": "webbing spider mites cobweb",
    "webs": "webbing spider mites cobweb",
    "cobweb": "webbing spider mites",
    "bugs": "mites insect pest",
    "bullseye": "concentric target rings bullseye",
    "target": "concentric target rings bullseye",
    "circles": "circular concentric rings spots",
    "rings": "concentric target rings",
    "holes": "shot hole perforation",
    "hole": "shot hole",
    "curl": "curling curled cupped",
    "curled": "curling curled cupped",
    "curling": "curling curled cupped",
    "cupped": "curling cupped upward",
    "rot": "rot rotting decay dark",
    "rotting": "rot rotting decay",
    "burned": "scorched brown edges burn",
    "burnt": "scorched brown edges burn",
    "scorch": "scorched burned brown",
    "orange": "orange rust pustules",
    "reddish": "reddish rust orange brown",
    "maize": "corn maize",
    "corn": "corn maize",
    "pepper": "bell pepper",
    "capsicum": "bell pepper",
    "citrus": "orange citrus",
    "zucchini": "squash",
    "pumpkin": "squash",
    "mottled": "mottling mosaic patches",
    "striped": "tiger stripe interveinal",
    "stripes": "tiger stripe interveinal",
    "wilted": "wither drooping collapse",
    "wilting": "wither drooping collapse",
    "wet": "water soaked damp humid",
    "greasy": "water soaked greasy",
    "specks": "small spots specks stippling",
    "speckled": "stippling speckled small spots",
    "dots": "tiny black dots spots",
    "stunted": "stunted small slow growth",
}

CROP_ALIASES: dict[str, str] = {
    "apple": "Apple",
    "blueberry": "Blueberry",
    "cherry": "Cherry",
    "corn": "Corn (Maize)",
    "maize": "Corn (Maize)",
    "grape": "Grape",
    "grapes": "Grape",
    "vine": "Grape",
    "orange": "Orange (Citrus)",
    "citrus": "Orange (Citrus)",
    "lemon": "Orange (Citrus)",
    "peach": "Peach",
    "bell pepper": "Bell Pepper",
    "pepper": "Bell Pepper",
    "capsicum": "Bell Pepper",
    "potato": "Potato",
    "potatoes": "Potato",
    "raspberry": "Raspberry",
    "soybean": "Soybean",
    "squash": "Squash",
    "zucchini": "Squash",
    "pumpkin": "Squash",
    "strawberry": "Strawberry",
    "tomato": "Tomato",
    "tomatoes": "Tomato",
}

STOPWORDS_EXTRA = {
    "plant", "plants", "leaf", "leaves", "looks", "look", "like", "have", "has",
    "getting", "there", "very", "some", "with", "from", "this", "that", "they",
    "them", "my", "our", "the", "and", "are", "was", "were", "also", "been",
    "seeing", "noticed", "found", "really", "little", "bit", "lot", "its",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _normalize_and_expand(text: str) -> str:
    tokens = _tokenize(text)
    expanded = list(tokens)
    for tok in tokens:
        if tok in DOMAIN_SYNONYMS:
            expanded.extend(DOMAIN_SYNONYMS[tok].split())
    return " ".join(expanded)


def _detect_crop(text: str, explicit_crop: str | None) -> str | None:
    if explicit_crop and explicit_crop.strip() and explicit_crop.lower() != "all":
        return explicit_crop.strip()

    low = text.lower()
    for alias in sorted(CROP_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return CROP_ALIASES[alias]
    return None


def _sanitize_error_message(message: str, secret: str) -> str:
    """Ensure the Gemini API key can never accidentally appear in error strings."""
    cleaned = message
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def _parse_gemini_json(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON returned by Gemini (strips optional code fences)."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)

    if not isinstance(data, dict):
        raise ValueError("Gemini response JSON is not an object.")

    summary = str(data.get("symptom_summary", "")).strip()
    if not summary:
        raise ValueError("Gemini response missing symptom_summary.")

    raw_diseases = data.get("possible_diseases") or []
    diseases: list[dict[str, Any]] = []
    for item in raw_diseases[:5]:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        likelihood = str(item.get("likelihood", "Moderate")).strip().title()
        if likelihood not in {"High", "Moderate", "Low"}:
            likelihood = "Moderate"
        diseases.append(
            {
                "name": str(item["name"]).strip(),
                "likelihood": likelihood,
                "reasoning": str(item.get("reasoning", "")).strip(),
                "in_plantvillage_library": bool(item.get("in_plantvillage_library", False)),
            }
        )

    care = [str(x).strip() for x in (data.get("plant_care_guidance") or []) if str(x).strip()][:6]
    questions = [
        str(x).strip() for x in (data.get("questions_to_narrow_down") or []) if str(x).strip()
    ][:4]
    expert_note = str(
        data.get("when_to_seek_expert")
        or "Consult a local agricultural extension officer if symptoms spread quickly or affect stems/fruit."
    ).strip()

    return {
        "symptom_summary": summary,
        "possible_diseases": diseases,
        "plant_care_guidance": care,
        "questions_to_narrow_down": questions,
        "when_to_seek_expert": expert_note,
    }


class NLPSymptomAnalyzer:
    """TF-IDF + Cosine Similarity matcher enhanced with Google Gemini API."""

    def __init__(self, settings: Settings, disease_db: DiseaseDatabase) -> None:
        self.settings = settings
        self.disease_db = disease_db
        self.records: list[dict[str, Any]] = disease_db.all()

        self.documents: list[str] = []
        self.doc_tokens: list[set[str]] = []
        for rec in self.records:
            raw_doc = " ".join(
                [
                    rec["display_name"],
                    rec["crop"],
                    rec["category"],
                    rec["summary"],
                    " ".join(rec["symptoms"]) * 2,
                    " ".join(rec["symptom_keywords"]) * 2,
                    rec["causes"],
                ]
            )
            expanded_doc = _normalize_and_expand(raw_doc)
            self.documents.append(expanded_doc)
            self.doc_tokens.append(
                {t for t in _tokenize(raw_doc) if len(t) > 2 and t not in STOPWORDS_EXTRA}
            )

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            min_df=1,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
        self.feature_names = np.array(self.vectorizer.get_feature_names_out())

    def analyze(
        self,
        symptoms: str,
        crop: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        cleaned_query = symptoms.strip()
        detected_crop = _detect_crop(cleaned_query, crop)
        expanded_query = _normalize_and_expand(cleaned_query)

        query_vec = self.vectorizer.transform([expanded_query])
        raw_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        raw_tokens = [
            t for t in _tokenize(cleaned_query) if len(t) > 2 and t not in STOPWORDS_EXTRA
        ]
        extracted_keywords = list(dict.fromkeys(raw_tokens))[:12]

        user_mentions_healthy = any(
            w in cleaned_query.lower() for w in ["healthy", "normal", "no spots", "fine", "clean"]
        )

        scored_indices: list[tuple[int, float, bool]] = []
        for idx, rec in enumerate(self.records):
            base = float(raw_scores[idx])
            crop_match = False
            if detected_crop:
                if (
                    detected_crop.lower() in rec["crop"].lower()
                    or rec["crop"].lower() in detected_crop.lower()
                ):
                    crop_match = True
                    base = base * 1.45 + (0.04 if crop and crop.lower() != "all" else 0.02)
            if rec["is_healthy"] and not user_mentions_healthy:
                base *= 0.45
            scored_indices.append((idx, min(base, 0.99), crop_match))

        scored_indices.sort(key=lambda item: item[1], reverse=True)
        top_items = scored_indices[:top_k]

        matches: list[dict[str, Any]] = []
        query_nz = query_vec.toarray().flatten()

        for rank, (idx, score, crop_match) in enumerate(top_items, start=1):
            rec = self.records[idx]
            doc_vec = self.tfidf_matrix[idx].toarray().flatten()
            overlap_weights = query_nz * doc_vec
            top_term_idx = np.argsort(overlap_weights)[::-1]
            matched_terms: list[str] = []
            for ti in top_term_idx:
                if overlap_weights[ti] <= 0:
                    break
                term = str(self.feature_names[ti])
                if term not in STOPWORDS_EXTRA:
                    matched_terms.append(term)
                if len(matched_terms) >= 6:
                    break

            explanation = self._build_explanation(rec, matched_terms, crop_match, score)
            matches.append(
                {
                    "rank": rank,
                    "similarity_score": round(score, 4),
                    "similarity_percent": round(score * 100.0, 1),
                    "matched_terms": matched_terms,
                    "explanation": explanation,
                    "crop_match": crop_match,
                    "disease": rec,
                }
            )

        best_score = matches[0]["similarity_score"] if matches else 0.0
        warning = None
        if best_score < 0.14:
            warning = (
                "Low local text similarity. Try describing more visible details such as crop name, "
                "spot color (brown, yellow, purple, gray), shape (rings, angular, powdery), "
                "location (lower leaves, undersides), or pests (webs, whiteflies)."
            )

        # Call Google Gemini API ONLY when GEMINI_API_KEY is configured on the backend
        gemini_analysis = None
        external_used = False
        external_provider = None
        external_summary = None
        external_error = None

        if self.settings.gemini_enabled:
            gemini_analysis, external_error = self._call_gemini_api(
                cleaned_query, detected_crop, matches[:4]
            )
            if gemini_analysis is not None:
                external_used = True
                external_provider = f"Google Gemini ({self.settings.gemini_model})"
                external_summary = gemini_analysis["symptom_summary"]

        method = "Local NLP (TF-IDF unigram/bigram + Cosine Similarity + synonym expansion)"
        if external_used:
            method += f" + Google Gemini API ({self.settings.gemini_model})"

        notice = (
            "These are TEXT-BASED POSSIBLE MATCHES generated using NLP symptom analysis "
            "(not an ML image diagnosis). Upload a clear leaf photo for MobileNetV2 visual screening."
        )

        return {
            "analysis_type": "nlp_symptom_match",
            "notice": notice,
            "method": method,
            "external_ai_used": external_used,
            "external_ai_provider": external_provider,
            "external_ai_summary": external_summary,
            "external_ai_error": external_error,
            "gemini_analysis": gemini_analysis,
            "query": cleaned_query,
            "detected_crop": detected_crop,
            "extracted_keywords": extracted_keywords,
            "matches": matches,
            "no_strong_match_warning": warning,
        }

    @staticmethod
    def _build_explanation(
        rec: dict[str, Any],
        matched_terms: list[str],
        crop_match: bool,
        score: float,
    ) -> str:
        parts = []
        if matched_terms:
            terms_str = ", ".join(f'"{t}"' for t in matched_terms[:4])
            parts.append(f"Matched symptom terms: {terms_str}.")
        else:
            parts.append("Low direct keyword overlap with your description.")

        if crop_match:
            parts.append(f"Crop aligns with {rec['crop']}.")

        if score >= 0.35:
            parts.append("Strong textual alignment with recorded symptoms.")
        elif score >= 0.18:
            parts.append("Moderate textual alignment — compare carefully with actual leaf photos.")
        else:
            parts.append(
                "Weak textual alignment — consider uploading a clear leaf photo for ML screening."
            )

        return " ".join(parts)

    def _call_gemini_api(
        self,
        query: str,
        crop: str | None,
        top_matches: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """
        Call the official Google Gemini REST API using `x-goog-api-key` header.
        Returns `(parsed_result, error_message)`. Never raises or leaks secrets.
        """
        api_key = self.settings.gemini_api_key.strip()
        model = self.settings.gemini_model.strip() or "gemini-3.5-flash-lite"
        url = f"{GEMINI_API_BASE}/{model}:generateContent"

        candidates = "\n".join(
            f"- {m['disease']['display_name']} ({m['similarity_percent']}% local similarity, "
            f"category: {m['disease']['category']}): {m['disease']['summary']}"
            for m in top_matches
        )

        prompt = (
            "You are PlantCare AI, a beginner-friendly agricultural assistant.\n"
            "Analyze the user's natural-language plant symptom description and respond strictly "
            "using the requested JSON schema.\n\n"
            "Rules:\n"
            "- Never claim an image was analyzed or give a definitive lab diagnosis.\n"
            "- Suggest 2 to 4 possible conditions (also consider abiotic stress like overwatering "
            "or nutrient deficiency if the symptoms fit better than a PlantVillage disease).\n"
            "- Set in_plantvillage_library=true ONLY if the condition clearly matches one of the "
            "PlantVillage candidates listed below.\n"
            "- Keep plant_care_guidance practical, safe, and beginner-friendly (3 to 5 concise bullets).\n"
            "- Avoid recommending dangerous banned pesticides; prefer safe cultural/organic steps "
            "and consulting local agricultural extension services for chemical treatments.\n\n"
            f"Reported crop: {crop or 'Not specified'}\n"
            f"User symptom description: {query}\n\n"
            f"Top local PlantVillage database candidates (from TF-IDF similarity):\n{candidates}"
        )

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 900,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.settings.gemini_timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)

            if resp.status_code == 400:
                return None, "Gemini API rejected the request (400). Check GEMINI_MODEL or input format."
            if resp.status_code in (401, 403):
                return None, "Gemini API authentication failed. Verify your GEMINI_API_KEY in backend environment variables."
            if resp.status_code == 404:
                return None, f"Gemini model '{model}' was not found or is unavailable for this key (404). Update GEMINI_MODEL in backend environment variables (e.g., gemini-3.5-flash-lite)."
            if resp.status_code == 429:
                return None, "Gemini API rate limit or quota reached (429). Showing local TF-IDF matches instead."
            if resp.status_code >= 500:
                return None, f"Gemini API is temporarily unavailable ({resp.status_code}). Showing local TF-IDF matches instead."
            resp.raise_for_status()

            body = resp.json()
            candidates_json = body.get("candidates") or []
            if not candidates_json:
                return None, "Gemini API returned no analysis candidates (possibly blocked by safety filters). Showing local TF-IDF matches instead."

            parts = candidates_json[0].get("content", {}).get("parts") or []
            raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            if not raw_text:
                return None, "Gemini API returned an empty response. Showing local TF-IDF matches instead."

            return _parse_gemini_json(raw_text), None

        except httpx.TimeoutException:
            return None, "Gemini API request timed out. Showing local TF-IDF matches instead."
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            safe = _sanitize_error_message(str(exc), api_key)
            return None, f"Could not parse Gemini response ({safe}). Showing local TF-IDF matches instead."
        except httpx.HTTPError as exc:
            safe = _sanitize_error_message(f"{type(exc).__name__}", api_key)
            return None, f"Network error contacting Gemini API ({safe}). Showing local TF-IDF matches instead."
