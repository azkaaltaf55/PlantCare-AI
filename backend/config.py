"""
PlantCare AI — Environment-Driven Configuration
===============================================
Reads settings from environment variables (and optionally a local `.env` file).
Secrets like LLM API keys are NEVER hardcoded or exposed in API responses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present(env_path: Path) -> None:
    """Tiny zero-dependency .env loader (falls back gracefully if absent)."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv_if_present(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    app_name: str = "PlantCare AI API"
    app_version: str = "1.0.0"

    # Paths
    base_dir: Path = BASE_DIR
    diseases_json_path: Path = BASE_DIR / "data" / "diseases.json"
    frontend_dist_dir: Path = BASE_DIR / "frontend" / "dist"

    # ML Settings
    model_id: str = os.getenv(
        "PLANTCARE_MODEL_ID",
        "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification",
    )
    model_path: str = os.getenv("PLANTCARE_MODEL_PATH", "")
    low_confidence_threshold: float = float(
        os.getenv("PLANTCARE_LOW_CONFIDENCE_THRESHOLD", "0.55")
    )
    max_image_size_mb: int = int(os.getenv("PLANTCARE_MAX_IMAGE_SIZE_MB", "10"))

    # Optional external LLM enrichment for NLP Symptom Analysis (off if key missing)
    llm_api_key: str = os.getenv("PLANTCARE_LLM_API_KEY", "")
    llm_base_url: str = os.getenv("PLANTCARE_LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("PLANTCARE_LLM_MODEL", "gpt-4o-mini")

    # CORS
    allowed_origins_raw: str = os.getenv(
        "PLANTCARE_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )

    @property
    def allowed_origins(self) -> list[str]:
        origins = [o.strip() for o in self.allowed_origins_raw.split(",") if o.strip()]
        return origins or ["*"]

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key.strip())


settings = Settings()
