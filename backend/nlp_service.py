"""
PlantCare AI — Real NLP Symptom Analysis Engine
================================================
Uses **scikit-learn TF-IDF Vectorization (unigrams + bigrams) and Cosine
Similarity** over the curated PlantVillage disease symptom corpus.

Honesty & Transparency:
- This does NOT pretend to be a custom-trained deep learning NLP model.
- It performs real statistical NLP (text normalization, synonym expansion,
  sublinear TF-IDF weighting, cosine similarity ranking, and matched-term
  extraction) completely locally with zero external API keys required.
- Optionally, if `PLANTCARE_LLM_API_KEY` is configured in `.env`, it calls an
  OpenAI-compatible API to generate a concise natural-language explanation and
  clearly reports `external_ai_used: true` and the provider/model name.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import Settings
from backend.disease_db import DiseaseDatabase

# Lightweight domain synonym expansion so everyday farmer descriptions match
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
    # Check multi-word aliases first (e.g. "bell pepper")
    for alias in sorted(CROP_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return CROP_ALIASES[alias]
    return None


class NLPSymptomAnalyzer:
    """TF-IDF + Cosine Similarity symptom matcher with optional external LLM note."""

    def __init__(self, settings: Settings, disease_db: DiseaseDatabase) -> None:
        self.settings = settings
        self.disease_db = disease_db
        self.records: list[dict[str, Any]] = disease_db.all()

        # Build weighted symptom corpus for every disease entry
        self.documents: list[str] = []
        self.doc_tokens: list[set[str]] = []
        for rec in self.records:
            # Repeat symptom phrases and keywords slightly so visual symptoms dominate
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

        # Meaningful query keywords for transparent UI display
        raw_tokens = [
            t for t in _tokenize(cleaned_query) if len(t) > 2 and t not in STOPWORDS_EXTRA
        ]
        extracted_keywords = list(dict.fromkeys(raw_tokens))[:12]

        # Score adjustment:
        # 1) Mild boost when crop matches (never forces a wrong match if score is zero).
        # 2) Slight penalty to "Healthy" entries unless user explicitly mentions healthy/normal.
        user_mentions_healthy = any(w in cleaned_query.lower() for w in ["healthy", "normal", "no spots", "fine", "clean"])

        scored_indices: list[tuple[int, float, bool]] = []
        for idx, rec in enumerate(self.records):
            base = float(raw_scores[idx])
            crop_match = False
            if detected_crop:
                if detected_crop.lower() in rec["crop"].lower() or rec["crop"].lower() in detected_crop.lower():
                    crop_match = True
                    # Give a clear crop alignment boost when user specifies the plant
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
                "Low text similarity. Try describing more visible details such as crop name, "
                "spot color (brown, yellow, purple, gray), shape (rings, angular, powdery), "
                "location (lower leaves, undersides), or pests (webs, whiteflies)."
            )

        # Optional external AI explanation (ONLY if PLANTCARE_LLM_API_KEY is set)
        external_summary = None
        external_used = False
        external_provider = None
        if self.settings.llm_enabled and matches:
            external_summary = self._optional_llm_summary(cleaned_query, detected_crop, matches[:3])
            if external_summary:
                external_used = True
                external_provider = f"{self.settings.llm_model} ({self.settings.llm_base_url})"

        method = "Local NLP (TF-IDF unigram/bigram + Cosine Similarity + synonym expansion)"
        if external_used:
            method += " + Optional External AI Explanation"

        return {
            "analysis_type": "nlp_symptom_match",
            "notice": (
                "These are TEXT-BASED POSSIBLE MATCHES ranked by NLP similarity against the "
                "38-class PlantVillage symptom database. They are NOT an ML image diagnosis."
            ),
            "method": method,
            "external_ai_used": external_used,
            "external_ai_provider": external_provider,
            "external_ai_summary": external_summary,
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
            parts.append("Weak textual alignment — consider uploading a clear leaf photo for ML screening.")

        return " ".join(parts)

    def _optional_llm_summary(
        self,
        query: str,
        crop: str | None,
        top_matches: list[dict[str, Any]],
    ) -> str | None:
        """Optionally enrich top local matches using an OpenAI-compatible API."""
        candidates = "\n".join(
            f"- {m['disease']['display_name']} ({m['similarity_percent']}% similarity): {m['disease']['summary']}"
            for m in top_matches
        )
        prompt = (
            "You are a concise agricultural assistant. A student described plant symptoms.\n"
            f"Crop: {crop or 'Not specified'}\n"
            f"Description: {query}\n"
            f"Top local database candidates:\n{candidates}\n\n"
            "Write a clear 3-4 sentence beginner-friendly explanation comparing these possible "
            "matches and suggesting safe next checks. Do NOT invent certainty or claim an image was analyzed."
        )
        try:
            url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.settings.llm_api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.settings.llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 220,
                "temperature": 0.3,
            }
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except Exception:
            # Fail gracefully back to local TF-IDF output without leaking keys or crashing
            return None
