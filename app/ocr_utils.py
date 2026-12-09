"""
OCR pipeline wrapper for SignBridge.

Delegates image OCR + layout ordering + Groq reconstruction + preservation validation
to the Phase 7 `MasterOrchestrator` (`input_type="image"`, `output_mode="text_only"`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from app._agent_bridge import get_orchestrator
from app.graph.state import ProcessRequest


def run_ocr_with_details(image_path: str | Path) -> Dict[str, Any]:
    """
    Run the Phase 7 OCR orchestrator on an image and return text + metadata.

    Returns dict with keys: `text`, `raw_text`, `language`, `method`, `warnings`.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    outcome = get_orchestrator().run(
        ProcessRequest(
            input_type="image",
            image_path=path,
            output_mode="text_only",
        )
    )

    if outcome.get("status") == "failed":
        errs = outcome.get("errors") or []
        code = errs[0].get("code", "") if errs else ""
        msg = errs[0].get("message", "OCR failed.") if errs else "OCR failed."
        if code == "ocr_unavailable":
            raise ImportError(
                f"{msg} Install PaddleOCR: pip install paddlepaddle paddleocr"
            )
        if code in ("no_text_found", "invalid_image"):
            raise ValueError(msg)
        raise RuntimeError(msg)

    results = outcome.get("results") or {}
    text = (results.get("original_text") or results.get("raw_ocr_text") or "").strip()
    if not text:
        raise ValueError("OCR returned no readable text from the image.")

    meta = outcome.get("metadata") or {}
    return {
        "text": text,
        "raw_text": results.get("raw_ocr_text") or text,
        "language": (outcome.get("language") or {}).get("code", "unknown"),
        "method": meta.get("reconstruction_method") or "raw",
        "warnings": [w.get("message", w.get("code", "")) for w in outcome.get("warnings") or []],
    }


def run_ocr_pipeline(image_path: str | Path) -> str:
    """
    Run the Phase 7 OCR pipeline on a single image and return extracted text.
    """
    return run_ocr_with_details(image_path)["text"]
