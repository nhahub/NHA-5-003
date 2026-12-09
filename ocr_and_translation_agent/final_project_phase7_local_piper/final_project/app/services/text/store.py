from __future__ import annotations

from typing import Dict

from app.core.config import Settings
from app.core.storage import write_json_atomic, write_text_atomic
from app.services.text.reconstruction import ReconstructionResult


def save_reconstruction(settings: Settings, request_id: str, result: ReconstructionResult) -> Dict[str, str]:
    """Persist raw OCR text, final text and the validation report as separate files under text/."""
    paths = {
        "raw_ocr": write_text_atomic(settings, request_id, "text/raw_ocr.txt", result.raw_text),
        "final_text": write_text_atomic(settings, request_id, "text/final_text.txt", result.text),
        "report": write_json_atomic(settings, request_id, "text/reconstruction_report.json", {
            "method": result.method, "used_fallback": result.used_fallback, "warnings": result.warnings,
            "review_crop_ids": result.review_crop_ids, "layout": result.layout,
            "validation": result.validation.to_dict(),
            "attempts": [[a.__dict__ for a in chunk] for chunk in result.attempts],
        }),
    }
    return {k: str(v) for k, v in paths.items()}
