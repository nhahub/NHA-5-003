from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Protocol, Sequence

from app.core.config import Settings
from app.core.storage import request_dir
from app.services.ocr.cropping import crop_regions, validate_image
from app.services.ocr.models import CropResult, OCRRun, Point
from app.services.ocr.routing import Recognizer, ScriptClassifier, recognize_crop

logger = logging.getLogger(__name__)


class Detector(Protocol):
    def detect(self, image_path) -> Sequence[Sequence[Point]]: ...


class OCRPipeline:
    """validate -> detect -> crop (bbox kept) -> classify -> route/fallback -> results."""

    def __init__(self, settings: Settings, detector: Detector,
                 classifier: ScriptClassifier, recognizers: Mapping[str, Recognizer]) -> None:
        self.settings = settings
        self.detector = detector
        self.classifier = classifier
        self.recognizers = recognizers

    def run(self, image_path, request_id: str) -> OCRRun:
        image = validate_image(image_path, self.settings)
        h, w = image.shape[:2]
        polygons = self.detector.detect(str(Path(image_path)))
        crops_dir = request_dir(self.settings, request_id, "crops")
        regions = crop_regions(image, polygons, crops_dir)
        warnings = []
        if not regions:
            warnings.append("no_text_detected")
        results = []
        for region in regions:
            outcome = recognize_crop(region.image_path, self.classifier, self.recognizers, self.settings)
            results.append(CropResult.from_parts(region, outcome))
        if results and not any(r.text for r in results):
            warnings.append("ocr_returned_no_text")
        if any(r.needs_review for r in results):
            warnings.append("some_crops_need_review")
        logger.info("OCR finished: %d crops, %d need review", len(results),
                    sum(r.needs_review for r in results))
        return OCRRun(crops=results, image_size=(w, h), warnings=warnings)
