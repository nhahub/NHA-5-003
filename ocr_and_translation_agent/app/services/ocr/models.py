from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class BBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @classmethod
    def from_polygon(cls, polygon: Sequence[Point]) -> "BBox":
        xs = [float(p[0]) for p in polygon]
        ys = [float(p[1]) for p in polygon]
        return cls(min(xs), min(ys), max(xs), max(ys))

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2

    @property
    def center_y(self) -> float:
        return (self.y_min + self.y_max) / 2


@dataclass(frozen=True)
class CropRegion:
    crop_id: str
    detector_index: int
    polygon: Tuple[Point, ...]
    bbox: BBox
    image_path: Path


@dataclass(frozen=True)
class Prediction:
    text: str
    confidence: float


@dataclass
class CropOutcome:
    text: str
    confidence: float
    model: str
    reason: str
    needs_review: bool
    review_reasons: List[str]
    predicted_script: str
    classifier_confidence: float
    comparison_performed: bool
    fallback_used: bool


@dataclass
class CropResult:
    """One recognized crop: text + OCR metadata + original position."""

    crop_id: str
    detector_index: int
    bbox: BBox
    polygon: Tuple[Point, ...]
    image_path: Path
    text: str
    confidence: float
    model: str
    reason: str
    needs_review: bool
    review_reasons: List[str]
    predicted_script: str
    classifier_confidence: float
    comparison_performed: bool
    fallback_used: bool
    reading_order: Optional[int] = None
    column_index: Optional[int] = None  # None = full-width / single column
    block_index: Optional[int] = None

    @classmethod
    def from_parts(cls, region: CropRegion, outcome: CropOutcome) -> "CropResult":
        return cls(
            crop_id=region.crop_id, detector_index=region.detector_index, bbox=region.bbox,
            polygon=region.polygon, image_path=region.image_path, text=outcome.text,
            confidence=outcome.confidence, model=outcome.model, reason=outcome.reason,
            needs_review=outcome.needs_review, review_reasons=list(outcome.review_reasons),
            predicted_script=outcome.predicted_script,
            classifier_confidence=outcome.classifier_confidence,
            comparison_performed=outcome.comparison_performed,
            fallback_used=outcome.fallback_used,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["image_path"] = str(self.image_path)
        return d


@dataclass
class OCRRun:
    crops: List[CropResult]
    image_size: Tuple[int, int]  # (width, height)
    warnings: List[str] = field(default_factory=list)
