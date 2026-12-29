"""
PlantCare AI — Real ML Image Classification Inference Pipeline
==============================================================
Uses a fine-tuned MobileNetV2 model trained on the 38-class PlantVillage dataset.

By default, loads:
    linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification

You can override this with your own model fine-tuned using `ml/train.py` by
setting `PLANTCARE_MODEL_PATH=/path/to/saved_model_dir`.

Important:
- NO fake, mock, or hardcoded predictions are ever returned.
- Every prediction computes genuine softmax probabilities from the neural network.
- Low-confidence predictions explicitly include an uncertainty warning.

CLI usage:
    python -m ml.predict path/to/leaf.jpg --top-k 5
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.55


@dataclass
class PredictionItem:
    rank: int
    label: str
    confidence: float  # Genuine softmax probability between 0.0 and 1.0
    confidence_percent: float


@dataclass
class InferenceResult:
    model_name: str
    model_source: str  # "local_finetuned" or "huggingface_pretrained"
    architecture: str
    device: str
    num_classes: int
    image_size: tuple[int, int]
    inference_time_ms: float
    top_prediction: PredictionItem
    top_k_predictions: list[PredictionItem]
    confidence_level: str  # "high", "moderate", "low"
    uncertainty_warning: str | None


class PlantDiseaseClassifier:
    """Thread-safe wrapper around MobileNetV2 plant disease classification."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        model_path: str | None = None,
        low_confidence_threshold: float = DEFAULT_LOW_CONFIDENCE_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path.strip() if model_path else None
        self.low_confidence_threshold = low_confidence_threshold
        self._requested_device = device

        # Loaded lazily on first call to `load()` or `predict()`
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._torchvision_transform: Any = None
        self._id2label: dict[int, str] = {}
        self._backend_type: str = "unloaded"  # "huggingface" or "torchvision"
        self.model_source: str = "unloaded"
        self.active_model_name: str = model_id
        self.architecture: str = "MobileNetV2"
        self.device: str = "cpu"
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load model weights and image preprocessor into memory."""
        if self.is_loaded:
            return

        import torch

        self._torch = torch
        if self._requested_device:
            self.device = self._requested_device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            # Case 1: User provided a locally fine-tuned model directory
            if self.model_path and Path(self.model_path).exists():
                local_dir = Path(self.model_path)
                if (local_dir / "config.json").exists():
                    self._load_huggingface(str(local_dir), source="local_finetuned")
                elif (local_dir / "model.pt").exists() and (local_dir / "class_names.json").exists():
                    self._load_torchvision_checkpoint(local_dir)
                else:
                    raise FileNotFoundError(
                        f"Directory {local_dir} must contain either Hugging Face config.json "
                        "or torchvision model.pt + class_names.json."
                    )
            else:
                # Case 2: Public pretrained PlantVillage MobileNetV2 from Hugging Face
                self._load_huggingface(self.model_id, source="huggingface_pretrained")

            self.load_error = None
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            raise

    def _load_huggingface(self, identifier: str, source: str) -> None:
        from torchvision import transforms
        from transformers import AutoModelForImageClassification

        # Use explicit preprocessing matching the model's preprocessor_config.json
        # (shortest_edge=256, center_crop=224x224, mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]).
        # This avoids legacy `MobileNetV2FeatureExtractor` compatibility errors on newer
        # versions of `transformers`.
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
        resize_edge = 256
        crop_size = 224

        local_preproc = Path(identifier) / "preprocessor_config.json"
        if local_preproc.is_file():
            cfg = json.loads(local_preproc.read_text(encoding="utf-8"))
            mean = cfg.get("image_mean", mean)
            std = cfg.get("image_std", std)
            resize_edge = cfg.get("size", {}).get("shortest_edge", resize_edge)
            crop_size = cfg.get("crop_size", {}).get("height", crop_size)

        self._processor = None
        self._torchvision_transform = transforms.Compose(
            [
                transforms.Resize(resize_edge),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        self._model = AutoModelForImageClassification.from_pretrained(identifier)
        self._model.to(self.device)
        self._model.eval()

        raw_id2label = self._model.config.id2label
        self._id2label = {int(k): str(v) for k, v in raw_id2label.items()}
        self._backend_type = "huggingface"
        self.model_source = source
        self.active_model_name = identifier
        archs = getattr(self._model.config, "architectures", None) or ["MobileNetV2ForImageClassification"]
        self.architecture = archs[0]

    def _load_torchvision_checkpoint(self, local_dir: Path) -> None:
        """Load a torchvision MobileNetV2 checkpoint produced by `ml/train.py`."""
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        with (local_dir / "class_names.json").open("r", encoding="utf-8") as fh:
            class_names = json.load(fh)

        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(class_names))

        state_dict = torch.load(local_dir / "model.pt", map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        self._model = model
        self._id2label = {idx: name for idx, name in enumerate(class_names)}
        self._torchvision_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._backend_type = "torchvision"
        self.model_source = "local_finetuned"
        self.active_model_name = str(local_dir)
        self.architecture = "torchvision.models.mobilenet_v2"

    @staticmethod
    def preprocess_pil(image: Image.Image) -> Image.Image:
        """Correct EXIF orientation (crucial for Android photos) and convert to RGB."""
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            pass
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    def predict_bytes(self, image_bytes: bytes, top_k: int = 5) -> InferenceResult:
        """Decode raw uploaded bytes and run full ML inference."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                rgb_image = self.preprocess_pil(img.copy())
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Invalid or corrupted image file. Please upload a valid JPG, PNG, or WebP leaf photo.") from exc

        return self.predict_image(rgb_image, top_k=top_k)

    def predict_file(self, path: str | Path, top_k: int = 5) -> InferenceResult:
        """Load an image file from disk and run full ML inference."""
        with Image.open(path) as img:
            rgb_image = self.preprocess_pil(img.copy())
        return self.predict_image(rgb_image, top_k=top_k)

    def predict_image(self, image: Image.Image, top_k: int = 5) -> InferenceResult:
        """Run forward pass and return genuine softmax probabilities for top-k classes."""
        self.load()
        torch = self._torch
        rgb_image = self.preprocess_pil(image)
        orig_size = rgb_image.size  # (width, height)

        if rgb_image.width < 16 or rgb_image.height < 16:
            raise ValueError("Image resolution is too small for reliable analysis (minimum 16x16 pixels).")

        start_time = time.perf_counter()

        with torch.no_grad():
            tensor = self._torchvision_transform(rgb_image).unsqueeze(0).to(self.device)
            if self._backend_type == "huggingface":
                logits = self._model(pixel_values=tensor).logits
            else:
                logits = self._model(tensor)

            probs = torch.softmax(logits[0], dim=-1)
            k = max(1, min(top_k, probs.shape[0]))
            top_probs, top_indices = torch.topk(probs, k=k)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        predictions: list[PredictionItem] = []
        for rank, (prob_t, idx_t) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), start=1):
            label = self._id2label.get(int(idx_t), f"Class_{idx_t}")
            prob = float(prob_t)
            predictions.append(
                PredictionItem(
                    rank=rank,
                    label=label,
                    confidence=round(prob, 6),
                    confidence_percent=round(prob * 100.0, 2),
                )
            )

        top_pred = predictions[0]
        if top_pred.confidence >= 0.80:
            confidence_level = "high"
            warning = None
        elif top_pred.confidence >= self.low_confidence_threshold:
            confidence_level = "moderate"
            warning = (
                "Moderate confidence. For a clearer result, retake the photo in natural daylight "
                "with a single affected leaf centered against a plain background."
            )
        else:
            confidence_level = "low"
            warning = (
                f"Low confidence ({top_pred.confidence_percent:.1f}%). The image may be blurry, "
                "contain multiple objects, show a crop outside the 38 PlantVillage classes, or "
                "not be a plant leaf. Treat this output as uncertain."
            )

        return InferenceResult(
            model_name=self.active_model_name,
            model_source=self.model_source,
            architecture=self.architecture,
            device=self.device,
            num_classes=len(self._id2label),
            image_size=orig_size,
            inference_time_ms=elapsed_ms,
            top_prediction=top_pred,
            top_k_predictions=predictions,
            confidence_level=confidence_level,
            uncertainty_warning=warning,
        )

    def get_status(self) -> dict[str, Any]:
        return {
            "loaded": self.is_loaded,
            "model_name": self.active_model_name,
            "model_source": self.model_source,
            "architecture": self.architecture,
            "device": self.device,
            "num_classes": len(self._id2label) if self.is_loaded else 38,
            "low_confidence_threshold": self.low_confidence_threshold,
            "load_error": self.load_error,
        }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run PlantCare AI disease classification on a leaf image.")
    parser.add_argument("image_path", help="Path to a leaf image (JPG, PNG, WebP)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top classes to show")
    parser.add_argument("--model-id", default=os.getenv("PLANTCARE_MODEL_ID", DEFAULT_MODEL_ID))
    parser.add_argument("--model-path", default=os.getenv("PLANTCARE_MODEL_PATH", ""))
    args = parser.parse_args()

    clf = PlantDiseaseClassifier(model_id=args.model_id, model_path=args.model_path or None)
    result = clf.predict_file(args.image_path, top_k=args.top_k)
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    _cli()
