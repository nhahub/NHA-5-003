"""Pure, deterministic OCR routing rules (no model imports -> fully unit-testable).

Ported from ocr/ocr_orchesterator.py with these fixes:
  * digit-only text is its own 'numeric' script (not 'unknown'; Arabic-Indic digits are not 'arabic')
  * score ties no longer always favour Arabic
  * review reasons are a list, not text appended to `reason`
"""
from __future__ import annotations

import re
from typing import Dict, Mapping, Protocol, Tuple

from app.core.config import Settings
from app.services.ocr.models import CropOutcome, Prediction

ARABIC_LETTER = re.compile(r"[\u0600-\u065F\u066E-\u06EF\u06FA-\u06FF]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]")


class ScriptClassifier(Protocol):
    def classify(self, image_path) -> Tuple[str, float]: ...


class Recognizer(Protocol):
    def recognize(self, image_path) -> Prediction: ...


def script_info(text: str) -> str:
    arabic = bool(ARABIC_LETTER.search(text))
    latin = bool(LATIN_LETTER.search(text))
    if arabic and latin:
        return "mixed"
    if arabic:
        return "arabic"
    if latin:
        return "latin"
    if DIGIT.search(text):
        return "numeric"
    return "unknown"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def candidate_score(prediction: Prediction, model_type: str) -> float:
    if not prediction.text.strip():
        return -1.0
    score = prediction.confidence
    script = script_info(prediction.text)
    if (model_type == "arabic" and script == "arabic") or (model_type == "english" and script == "latin"):
        score += 0.02
    elif script == "unknown":
        score -= 0.02
    return score


def choose_prediction(arabic: Prediction, english: Prediction, settings: Settings) -> Dict:
    ar_name, en_name = settings.arabic_rec_model, settings.english_rec_model
    if not arabic.text and not english.text:
        return {"text": "", "confidence": 0.0, "model": "none",
                "reason": "Both models returned empty text", "needs_review": True}
    if not arabic.text:
        selected, model, reason = english, en_name, "Arabic OCR returned no text"
    elif not english.text:
        selected, model, reason = arabic, ar_name, "English OCR returned no text"
    else:
        sa, se = candidate_score(arabic, "arabic"), candidate_score(english, "english")
        if sa > se or (sa == se and arabic.confidence >= english.confidence):
            selected, model, reason = arabic, ar_name, "Arabic candidate had the higher adjusted score"
        else:
            selected, model, reason = english, en_name, "English candidate had the higher adjusted score"
    disagree = bool(arabic.text) and bool(english.text) and normalize(arabic.text) != normalize(english.text)
    if disagree:
        reason += "; model outputs differ"
    needs_review = (disagree or selected.confidence < settings.review_threshold
                    or not arabic.text or not english.text)
    return {"text": selected.text, "confidence": selected.confidence, "model": model,
            "reason": reason, "needs_review": needs_review}


def first_model_for(predicted_script: str, classifier_confidence: float, settings: Settings) -> str:
    if classifier_confidence >= settings.classifier_threshold:
        if predicted_script == "arabic":
            return "arabic"
        if predicted_script == "latin":
            return "english"
    return "both"


def recognize_crop(image_path, classifier: ScriptClassifier,
                   recognizers: Mapping[str, Recognizer], settings: Settings) -> CropOutcome:
    """Classify one crop, route it to the right recognizer, fall back when needed."""
    predicted, cls_conf = classifier.classify(image_path)
    first_model = first_model_for(predicted, cls_conf, settings)
    comparison = False
    fallback = False
    ar_name, en_name = settings.arabic_rec_model, settings.english_rec_model

    if first_model == "both":
        arabic = recognizers["arabic"].recognize(image_path)
        english = recognizers["english"].recognize(image_path)
        result = choose_prediction(arabic, english, settings)
        comparison = True
        result["reason"] = (f"Classifier predicted {predicted} ({cls_conf:.3f}); "
                            f"both OCR models compared. " + result["reason"])
    else:
        other = "english" if first_model == "arabic" else "arabic"
        first_name = ar_name if first_model == "arabic" else en_name
        second_name = en_name if first_model == "arabic" else ar_name
        first = recognizers[first_model].recognize(image_path)
        if not first.text.strip() or first.confidence < settings.review_threshold:
            second = recognizers[other].recognize(image_path)
            fallback = comparison = True
            arabic, english = (first, second) if first_model == "arabic" else (second, first)
            result = choose_prediction(arabic, english, settings)
            result["reason"] = (f"{first_name} failed or had low confidence; "
                                f"{second_name} fallback attempted. " + result["reason"])
        else:
            result = {"text": first.text, "confidence": first.confidence, "model": first_name,
                      "reason": f"Visual classifier routed to {first_name}"}

    text = result.get("text", "").strip()
    confidence = result.get("confidence", 0.0)
    reasons = []
    if not text:
        reasons.append("OCR returned empty text")
    if confidence < settings.review_threshold:
        reasons.append("OCR confidence below review threshold")
    if script_info(text) == "mixed":
        reasons.append("Mixed-script output")
    if fallback:
        reasons.append("Fallback OCR was required")
    if predicted in ("numeric", "unknown") and not comparison:
        reasons.append("Numeric/unknown classification without model comparison")
    if result.get("needs_review") and "model outputs differ" in result["reason"]:
        reasons.append("OCR models disagreed")

    return CropOutcome(
        text=text, confidence=confidence, model=result["model"], reason=result["reason"],
        needs_review=bool(reasons), review_reasons=reasons, predicted_script=predicted,
        classifier_confidence=cls_conf, comparison_performed=comparison, fallback_used=fallback,
    )
