"""
PlantCare AI — Disease Information Database Loader
==================================================
Loads structured agricultural information and care recommendations for all
38 PlantVillage classes from `data/diseases.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DiseaseDatabase:
    def __init__(self, json_path: Path) -> None:
        self.json_path = json_path
        self._records: list[dict[str, Any]] = []
        self._by_label: dict[str, dict[str, Any]] = {}
        self._by_id: dict[str, dict[str, Any]] = {}
        self._crops: list[str] = []
        self._categories: list[str] = []
        self._load()

    def _load(self) -> None:
        with self.json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list) or not data:
            raise ValueError(f"Disease database at {self.json_path} is empty or invalid.")

        self._records = data
        self._by_label = {r["label"].lower(): r for r in data}
        self._by_id = {r["id"]: r for r in data}
        self._crops = sorted({r["crop"] for r in data})
        self._categories = sorted({r["category"] for r in data})

    def all(self) -> list[dict[str, Any]]:
        return list(self._records)

    def get_by_label(self, label: str) -> dict[str, Any] | None:
        return self._by_label.get(label.strip().lower())

    def get_by_id(self, disease_id: str) -> dict[str, Any] | None:
        return self._by_id.get(disease_id.strip())

    def get_crops(self) -> list[str]:
        return list(self._crops)

    def get_categories(self) -> list[str]:
        return list(self._categories)

    def search(
        self,
        query: str | None = None,
        crop: str | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        results = self._records

        if crop and crop.lower() != "all":
            c_low = crop.lower()
            results = [r for r in results if c_low in r["crop"].lower()]

        if category and category.lower() != "all":
            cat_low = category.lower()
            results = [r for r in results if r["category"].lower() == cat_low]

        if query and query.strip():
            q = query.strip().lower()
            filtered = []
            for r in results:
                haystack = " ".join(
                    [
                        r["display_name"],
                        r["label"],
                        r["crop"],
                        r["category"],
                        r["pathogen"],
                        r["summary"],
                        " ".join(r["symptoms"]),
                        " ".join(r["symptom_keywords"]),
                    ]
                ).lower()
                if q in haystack:
                    filtered.append(r)
            results = filtered

        return results

    def stats(self) -> dict[str, Any]:
        healthy = sum(1 for r in self._records if r["is_healthy"])
        diseased = len(self._records) - healthy
        return {
            "total_classes": len(self._records),
            "disease_classes": diseased,
            "healthy_classes": healthy,
            "total_crops": len(self._crops),
            "crops": self._crops,
            "categories": self._categories,
        }
