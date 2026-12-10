from __future__ import annotations

from typing import Optional

SUPPORTED_LANGUAGES = ("en", "ar")
_ALIASES = {"en": "en", "eng": "en", "english": "en", "ar": "ar", "ara": "ar", "arabic": "ar"}


def normalize_language(code: Optional[str]) -> Optional[str]:
    """'en-US' / 'English' -> 'en'; unsupported or empty -> None."""
    if not code:
        return None
    key = code.strip().lower().replace("_", "-").split("-")[0]
    return _ALIASES.get(key)
