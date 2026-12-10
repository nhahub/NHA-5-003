"""Content-preservation validation for LLM-reconstructed text.

Goal: the reconstruction may only change *formatting* (line breaks, spacing, punctuation spacing, case of
ordinary words, Arabic diacritics/tatweel, Unicode form, hyphenation at line ends). Anything else fails.

Checks (all on the raw OCR text vs the candidate):
  * missing / added words, repeated-word count changes, changed (substituted) words
  * numbers and digit-bearing identifiers (exact, as written)
  * dates and phone numbers (phone *spacing* is treated as formatting, digits are not)
  * names / identifiers: Capitalized, ALL-CAPS, mixed alphanumeric, emails/URLs (case-sensitive)
  * word order (exact: formatting never changes token order)
  * completeness / coverage, and suspicious signs (assistant commentary, dissimilar substitutions)

This is a lexical check. It deliberately does not use semantic similarity, which cannot guarantee that
numbers, names or exact wording were preserved. Known limitations: Arabic names are covered only by the
general word checks (no capitalization cue); a candidate that fails is never returned -- the caller falls
back to the raw OCR text.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Tuple

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_TOKEN = re.compile(r"[^\W_]+(?:[.,:/@'\u2019\-][^\W_]+)*", re.UNICODE)

_EN_MONTHS = r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
_AR_MONTHS = "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
_DATE_PATTERNS = [
    re.compile(r"(?<!\d)\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}(?!\d)"),
    re.compile(rf"(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_EN_MONTHS}|{_AR_MONTHS})\.?,?\s+\d{{2,4}}(?!\d)", re.I),
    re.compile(rf"(?<![A-Za-z])(?:{_EN_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{2,4}}(?!\d)", re.I),
]
_PHONE = re.compile(r"(?<![\w.])(\+|00)?\d[\d\s().\-]{5,}\d(?![\w])")
_COMMENTARY = re.compile(
    r"^\s*(?:here\s+is|here's|here\s+are|sure[,!.\s]|certainly|of\s+course|below\s+is|"
    r"the\s+(?:reconstructed|corrected|cleaned|formatted)\b|note\s*:|explanation\s*:|"
    r"i\s+(?:have|'ve)\b|as\s+an\s+ai\b|إليك|فيما\s+يلي|هذا\s+هو\s+النص)", re.I | re.M)
_HYPHEN_BREAK = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")


def _normalize(text: str) -> str:
    return _DIACRITICS.sub("", unicodedata.normalize("NFKC", text or ""))


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(_normalize(text))


def _is_number_like(token: str) -> bool:
    return any(c.isdigit() for c in token)


def _is_important(token: str) -> bool:
    if _is_number_like(token) or "@" in token or "/" in token:
        return True
    letters = [c for c in token if c.isalpha()]
    if not letters or not all("LATIN" in unicodedata.name(c, "") for c in letters):
        return False
    return (len(letters) >= 2 and token.isupper()) or (token[0].isupper() and len(token) > 1)


def _extract(text: str) -> Tuple[List[str], List[str], str]:
    """Return (dates, phones, text with phone numbers' internal formatting normalized)."""
    text = _normalize(text)
    dates, masked = [], text
    for pattern in _DATE_PATTERNS:
        for m in pattern.finditer(masked):
            dates.append(re.sub(r"\s+", " ", m.group(0)).casefold())
        masked = pattern.sub(lambda m: "\x00" * len(m.group(0)), masked)
    phones: List[str] = []

    def phone_sub(m: "re.Match") -> str:
        digits = re.sub(r"\D", "", m.group(0))
        plus = m.group(1) in ("+", "00")
        if len(digits) >= 9 or (plus and len(digits) >= 7):
            norm = ("+" if m.group(0).lstrip().startswith("+") else "") + digits
            phones.append(norm)
            return norm
        return m.group(0)

    normalized = _PHONE.sub(phone_sub, masked)
    # restore dates (they were masked only to keep them out of phone detection)
    it = iter(dates)
    normalized = re.sub("\x00+", lambda m: next(it, ""), normalized)
    return dates, phones, normalized


@dataclass
class ValidationReport:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    missing_tokens: Dict[str, int] = field(default_factory=dict)
    added_tokens: Dict[str, int] = field(default_factory=dict)
    repeat_changes: Dict[str, List[int]] = field(default_factory=dict)  # token -> [source count, output count]
    changed_words: List[dict] = field(default_factory=list)
    numbers_missing: Dict[str, int] = field(default_factory=dict)
    numbers_added: Dict[str, int] = field(default_factory=dict)
    dates_missing: Dict[str, int] = field(default_factory=dict)
    dates_added: Dict[str, int] = field(default_factory=dict)
    phones_missing: Dict[str, int] = field(default_factory=dict)
    phones_added: Dict[str, int] = field(default_factory=dict)
    important_missing: Dict[str, int] = field(default_factory=dict)
    order_similarity: float = 1.0
    first_order_difference: Optional[int] = None
    completeness: float = 1.0
    coverage: float = 1.0
    formatting_normalizations: List[str] = field(default_factory=list)
    suspicious: List[str] = field(default_factory=list)
    original_token_count: int = 0
    output_token_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def difference_size(self) -> int:
        return (sum(self.missing_tokens.values()) + sum(self.added_tokens.values())
                + len(self.changed_words) + len(self.repeat_changes) + len(self.reasons))


def _compare(original: str, output: str, order_threshold: float) -> ValidationReport:
    o_dates, o_phones, o_text = _extract(original)
    n_dates, n_phones, n_text = _extract(output)
    orig, out = _TOKEN.findall(o_text), _TOKEN.findall(n_text)
    report = ValidationReport(passed=True, original_token_count=len(orig), output_token_count=len(out))
    if not orig:
        if out:
            report.reasons.append("output_not_empty_but_input_empty")
            report.added_tokens = dict(Counter(out))
        report.passed = not report.reasons
        return report

    lo, lout = Counter(t.casefold() for t in orig), Counter(t.casefold() for t in out)
    report.missing_tokens = {t: c for t, c in lo.items() if t not in lout}
    report.added_tokens = {t: c for t, c in lout.items() if t not in lo}
    report.repeat_changes = {t: [lo[t], lout[t]] for t in lo if t in lout and lo[t] != lout[t]}
    num_o = Counter(t for t in orig if _is_number_like(t))
    num_n = Counter(t for t in out if _is_number_like(t))
    report.numbers_missing, report.numbers_added = dict(num_o - num_n), dict(num_n - num_o)
    report.dates_missing, report.dates_added = dict(Counter(o_dates) - Counter(n_dates)), dict(Counter(n_dates) - Counter(o_dates))
    report.phones_missing, report.phones_added = dict(Counter(o_phones) - Counter(n_phones)), dict(Counter(n_phones) - Counter(o_phones))
    report.important_missing = dict(Counter(t for t in orig if _is_important(t)) - Counter(out))
    report.completeness = round(len(out) / len(orig), 4)

    matcher = SequenceMatcher(None, [t.casefold() for t in orig], [t.casefold() for t in out], autojunk=False)
    report.order_similarity = round(matcher.ratio(), 4)
    report.coverage = round(sum(b.size for b in matcher.get_matching_blocks()) / len(orig), 4)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                a, b = orig[i1 + k], out[j1 + k]
                sim = round(SequenceMatcher(None, a.casefold(), b.casefold()).ratio(), 3)
                report.changed_words.append({"position": i1 + k, "original": a, "output": b,
                                             "similarity": sim,
                                             "kind": "spelling_like" if sim >= 0.8 else "different_word"})
    report.changed_words = report.changed_words[:50]

    same_words = not report.missing_tokens and not report.added_tokens and not report.repeat_changes
    if same_words and sum(lo.values()) == sum(lout.values()):
        so, sn = [t.casefold() for t in orig], [t.casefold() for t in out]
        if so != sn and report.order_similarity < order_threshold:
            report.first_order_difference = next((i for i, (a, b) in enumerate(zip(so, sn)) if a != b), None)
            report.reasons.append("reordered")

    if report.missing_tokens:
        report.reasons.append("missing_tokens")
    if report.added_tokens:
        report.reasons.append("added_tokens")
    if report.repeat_changes:
        report.reasons.append("repeat_count_changed")
    if report.changed_words:
        report.reasons.append("changed_words")
    if report.numbers_missing or report.numbers_added:
        report.reasons.append("numbers_changed")
    if report.dates_missing or report.dates_added:
        report.reasons.append("dates_changed")
    if report.phones_missing or report.phones_added:
        report.reasons.append("phones_changed")
    if report.important_missing:
        report.reasons.append("important_tokens_changed")
    if any(c["similarity"] < 0.5 and not _is_number_like(c["original"]) for c in report.changed_words):
        report.suspicious.append("dissimilar_substitution")
    if _COMMENTARY.search(_normalize(output)) and not _COMMENTARY.search(_normalize(original)):
        report.suspicious.append("llm_commentary")
    for flag in report.suspicious:
        report.reasons.append(flag)
    report.passed = not report.reasons
    return report


def validate_preservation(original: str, output: str, order_threshold: float = 1.0) -> ValidationReport:
    """Compare `original` (raw OCR text) with `output` (candidate). `order_threshold=1.0` means exact order."""
    best = _compare(original, output, order_threshold)
    if not best.passed and _HYPHEN_BREAK.search(original or ""):
        joined = _compare(_HYPHEN_BREAK.sub(r"\1\2", original), output, order_threshold)
        if (joined.passed, -joined.difference_size()) > (best.passed, -best.difference_size()):
            joined.formatting_normalizations.append("hyphenation_joined")
            best = joined
    return best
