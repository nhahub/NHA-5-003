"""Natural-language detection for recognized text (English, Arabic, mixed, unknown).

Independent of OCR: it never looks at crops or OCR models. Script classification (what writing
system a crop contains) is a different concern, handled in services/ocr.

Method (deterministic, no extra dependencies):
  1. Split the text into runs by writing system (Arabic-script letters vs Latin letters). Digits,
     spaces and punctuation stay attached to the preceding run, so segments always concatenate back
     to the exact input.
  2. Score each run. Arabic script -> Arabic, unless it contains letters that mark Persian/Urdu etc.
     Latin script -> English only with supporting evidence (common English words) or enough text;
     accented Latin letters (French, Spanish, ...) are NOT assumed to be English.
  3. Combine: both languages present -> "mixed"; nothing reliable -> "unknown".

Limitations (by design, to avoid unreliable assumptions): only English and Arabic are supported;
unaccented text in another Latin-script language is indistinguishable from English by script alone and
gets low/medium confidence; single words are never reported as reliable.
"""
from __future__ import annotations

import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

RELIABLE_CONFIDENCE = 0.7

# Arabic-script letters that mark Persian/Urdu/Pashto/etc. (Kaf/Yeh variants are excluded because
# Arabic OCR frequently emits them for ordinary Arabic).
_NON_ARABIC_MARKERS = frozenset("\u067E\u0686\u0698\u06AF\u0679\u0688\u0691\u06BA\u06BE\u06C1\u06C3\u06D2\u06C0")
_OPENERS = frozenset("([{\u00AB\u201C\u2018\"'")

_ENGLISH_WORDS = frozenset("""
the a an and or of to in is are was were be been being for on at with as by it its this that these those
from you your yours i me my we our us he him his she her they them their how what when where who whom why
which not no yes hello hi hey please thanks thank can could will would shall should may might must do does
did done have has had but if so than then there here all any some each every about into over after before
up down out off again more most other such only own same too very just also welcome good morning evening
night today tomorrow help name time one two""".split())


@dataclass
class LanguageSegment:
    text: str
    language: str  # "en" | "ar" | "unknown"
    confidence: float
    start: int
    end: int
    script: Optional[str]  # "arabic" | "latin" | None


@dataclass
class LanguageDetection:
    language: str  # "en" | "ar" | "mixed" | "unknown"
    confidence: float
    reliable: bool
    segments: List[LanguageSegment]
    dominant_script: Optional[str]
    letter_counts: Dict[str, int]
    reasons: List[str] = field(default_factory=list)
    text_length: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _script_of(ch: str) -> Optional[str]:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if name.startswith("ARABIC"):
        return "arabic"
    if name.startswith("LATIN"):
        return "latin"
    return None


def _split_runs(text: str) -> List[tuple]:
    letters = [(i, _script_of(c)) for i, c in enumerate(text)]
    letters = [(i, s) for i, s in letters if s]
    if not letters:
        return [(0, len(text), None)]
    cuts = []
    for (_, prev_script), (idx, script) in zip(letters, letters[1:]):
        if script != prev_script:
            cut = idx
            floor = max(i for i, _ in letters if i < idx) + 1
            while cut > floor and text[cut - 1] in _OPENERS:
                cut -= 1
            cuts.append((cut, script))
    bounds = [0] + [c for c, _ in cuts] + [len(text)]
    scripts = [letters[0][1]] + [s for _, s in cuts]
    return [(bounds[i], bounds[i + 1], scripts[i]) for i in range(len(scripts))]


def _word_count(run: str) -> int:
    return sum(1 for w in run.split() if any(_script_of(c) for c in w))


def _score_arabic(run: str, letters: int):
    markers = sum(1 for c in run if c in _NON_ARABIC_MARKERS)
    if markers >= 2 or (markers and markers / max(letters, 1) >= 0.1):
        return "unknown", 0.3, "arabic_script_other_language_markers"
    if letters >= 4:
        if _word_count(run) < 2:  # a single word is never "reliable"
            return "ar", 0.65, "single_word"
        return "ar", 0.95, None
    if letters >= 2:
        return "ar", 0.7, None
    return "unknown", 0.4, "single_arabic_letter"


def _score_latin(run: str, letters: int):
    if any(ord(c) > 127 and _script_of(c) == "latin" for c in run):
        return "unknown", 0.3, "accented_latin_not_assumed_english"
    if letters < 2:
        return "unknown", 0.3, "single_latin_letter"
    words = [w for w in "".join(c.lower() if c.isascii() and (c.isalpha() or c == "'") else " "
                                for c in run).split() if w]
    hits = sum(1 for w in words if w.strip("'") in _ENGLISH_WORDS)
    if hits:
        if len(words) < 2:  # a single word is never "reliable"
            return "en", 0.6, "single_word"
        return "en", min(0.95, 0.8 + 0.05 * hits), None
    if len(words) >= 3:
        return "en", 0.65, "no_common_english_words"
    if len(words) == 2:
        return "en", 0.6, "short_text_no_common_english_words"
    if len(words) == 1 and len(words[0]) >= 3:
        return "en", 0.5, "single_word"
    return "unknown", 0.4, "too_short"


def detect_language(text: Optional[str], *, min_confidence: float = 0.5) -> LanguageDetection:
    text = text or ""
    reasons: List[str] = []
    segments: List[LanguageSegment] = []
    counts = {"arabic": 0, "latin": 0}
    weights: List[tuple] = []

    for start, end, script in _split_runs(text):
        run = text[start:end]
        letters = sum(1 for c in run if _script_of(c) == script) if script else 0
        if script == "arabic":
            lang, conf, why = _score_arabic(run, letters)
        elif script == "latin":
            lang, conf, why = _score_latin(run, letters)
        else:
            lang, conf, why = "unknown", 0.0, "no_letters"
        if conf < min_confidence:
            lang = "unknown"
        if why:
            reasons.append(why)
        if script:
            counts[script] += letters
        segments.append(LanguageSegment(run, lang, round(conf, 3), start, end, script))
        if lang in ("en", "ar"):
            weights.append((letters, conf, lang))

    total_letters = counts["arabic"] + counts["latin"]
    dominant = None
    if total_letters:
        dominant = "arabic" if counts["arabic"] >= counts["latin"] else "latin"
    present = {lang for _, _, lang in weights}
    if not present:
        language, confidence = "unknown", 0.0
        if not total_letters:
            reasons.append("no_letters")
    else:
        reliable_letters = sum(w for w, _, _ in weights)
        mean = sum(w * c for w, c, _ in weights) / max(reliable_letters, 1)
        confidence = round(mean * (reliable_letters / max(total_letters, 1)), 3)
        language = "mixed" if present == {"en", "ar"} else next(iter(present))
        if confidence < min_confidence:
            language = "unknown"
            reasons.append("low_confidence")
    return LanguageDetection(
        language=language, confidence=confidence,
        reliable=language != "unknown" and confidence >= RELIABLE_CONFIDENCE,
        segments=segments, dominant_script=dominant, letter_counts=dict(counts),
        reasons=sorted(set(reasons)), text_length=len(text),
    )
