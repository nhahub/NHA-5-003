"""Adapters around the EXISTING PaddleOCR / sklearn code. Heavy imports are lazy.

NOTE: these wrap the proven calls from crop_text.py / ocr_orchesterator.py unchanged.
Possible optimisation (use paddleocr's detection-only / recognition-only classes) is
deliberately deferred until it can be benchmarked on a machine with PaddleOCR installed.
"""
from __future__ import annotations

import json
from typing import List, Sequence

from app.core.config import Settings
from app.services.ocr.classifier import HogScriptClassifier  # noqa: F401  (re-exported for compatibility)
from app.services.ocr.models import Point, Prediction


def _as_dict(result):
    data = result.json
    return json.loads(data) if isinstance(data, str) else data


def _make_ocr(det_name: str, rec_name: str):
    from paddleocr import PaddleOCR

    return PaddleOCR(
        text_detection_model_name=det_name,
        text_recognition_model_name=rec_name,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )


class PaddleDetector:
    """Same call as crop_text.py, but with the detection model named explicitly."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ocr = None

    def detect(self, image_path) -> Sequence[Sequence[Point]]:
        if self._ocr is None:
            self._ocr = _make_ocr(self._settings.detection_model, self._settings.english_rec_model)
        polygons: List = []
        for result in self._ocr.predict(str(image_path)):
            polygons.extend(_as_dict(result).get("res", {}).get("dt_polys", []))
        return polygons


class PaddleRecognizer:
    """Lazy-loaded recognizer; text/confidence aggregation identical to extract_prediction()."""

    def __init__(self, settings: Settings, rec_model_name: str) -> None:
        self._settings = settings
        self._rec_model_name = rec_model_name
        self._ocr = None

    def recognize(self, image_path) -> Prediction:
        if self._ocr is None:
            self._ocr = _make_ocr(self._settings.detection_model, self._rec_model_name)
        texts, scores = [], []
        for result in self._ocr.predict(str(image_path)):
            res = _as_dict(result).get("res", {})
            texts.extend(res.get("rec_texts", []))
            scores.extend(res.get("rec_scores", []))
        pairs = [(str(t).strip(), float(s)) for t, s in zip(texts, scores) if str(t).strip()]
        if not pairs:
            return Prediction("", 0.0)
        return Prediction(" ".join(t for t, _ in pairs), sum(s for _, s in pairs) / len(pairs))


def build_default_pipeline(settings: Settings, *, check_classifier: bool = True):
    """Assemble the real pipeline. The classifier is verified eagerly (fail fast with a clear error);
    PaddleOCR models still load lazily on first use."""
    from app.services.ocr.pipeline import OCRPipeline

    classifier = HogScriptClassifier(settings)
    if check_classifier:
        classifier.load()
    return OCRPipeline(
        settings,
        PaddleDetector(settings),
        classifier,
        {"arabic": PaddleRecognizer(settings, settings.arabic_rec_model),
         "english": PaddleRecognizer(settings, settings.english_rec_model)},
    )
