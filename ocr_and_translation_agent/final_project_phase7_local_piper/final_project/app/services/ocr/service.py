from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.core.storage import write_json_atomic
from app.services.ocr.models import OCRRun
from app.services.ocr.pipeline import OCRPipeline


def process_image(image_path, request_id: str, *, pipeline: OCRPipeline, settings: Settings,
                  persist: bool = True) -> OCRRun:
    """Run OCR on one image. Raw OCR results are stored separately (ocr/ocr_results.json),
    never mixed with the final reconstructed text."""
    run = pipeline.run(image_path, request_id)
    if persist:
        write_json_atomic(settings, request_id, "ocr/ocr_results.json", {
            "source_image": Path(image_path).name,
            "image_size": {"width": run.image_size[0], "height": run.image_size[1]},
            "warnings": run.warnings,
            "crops": [c.to_dict() for c in run.crops],
        })
    return run
