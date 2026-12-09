"""Deterministic task planner: language + output mode -> which operations to run (no LLM involved)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List


@dataclass
class TaskPlan:
    translate: str = "none"        # "none" | "full" (English text) | "segments" (mixed text)
    speak_original: bool = False   # audio of the original text (English, or Arabic for Arabic input)
    speak_arabic: bool = False     # audio of the Arabic translation
    expose_translation: bool = False
    expose_audio: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def needs_translation(self) -> bool:
        return self.translate != "none"

    @property
    def needs_audio(self) -> bool:
        return self.speak_original or self.speak_arabic

    def to_dict(self) -> dict:
        return asdict(self)


def plan_tasks(language: str, output_mode: str) -> TaskPlan:
    """Rules
    * en    : translate to Arabic; audio = English original + Arabic translation
    * ar    : nothing to translate (Arabic->English is intentionally unsupported); audio = Arabic original
    * mixed : translate ONLY the English segments; one Arabic audio of the combined text (no duplicate Arabic)
    * other : text only, with a warning (never guess a language)
    Output modes narrow this: text_only (no translation/audio), translation_only (no audio),
    audio_only (audio only; translation may run internally but is not exposed), all (default).
    """
    plan = TaskPlan()
    if language not in ("en", "ar", "mixed"):
        plan.warnings.append("language_unknown")
        return plan
    wants_translation = output_mode in ("all", "translation_only", "audio_only")
    wants_audio = output_mode in ("all", "audio_only")

    if language == "ar":
        if output_mode == "translation_only":
            plan.warnings.append("translation_not_applicable")
        plan.speak_original = wants_audio
    else:
        if wants_translation:
            plan.translate = "full" if language == "en" else "segments"
        plan.speak_arabic = wants_audio
        if language == "en":
            plan.speak_original = wants_audio
        elif wants_audio:
            plan.warnings.append("mixed_original_audio_not_generated")
    plan.expose_translation = output_mode in ("all", "translation_only") and plan.needs_translation
    plan.expose_audio = wants_audio
    return plan
