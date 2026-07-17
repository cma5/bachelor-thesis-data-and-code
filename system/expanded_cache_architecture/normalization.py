import re
from functools import lru_cache
from typing import Optional

from . import config

try:
    from spellchecker import SpellChecker
except ImportError:  # Allows the app to start before optional deps are installed.
    SpellChecker = None  # type: ignore[assignment]

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_REMOVE_FOR_EXACT = str.maketrans("", "", ".,")


@lru_cache(maxsize=1)
def _get_spellchecker() -> Optional["SpellChecker"]:
    if not config.SPELLCHECK_ENABLED or SpellChecker is None:
        return None

    checker = SpellChecker(
        language=config.SPELLCHECK_LANGUAGE,
        distance=config.SPELLCHECK_DISTANCE,
    )
    if config.SPELLCHECK_EXTRA_WORDS:
        checker.word_frequency.load_words(config.SPELLCHECK_EXTRA_WORDS)
    return checker


def _should_preserve_word(original: str, lowered: str) -> bool:
    if len(lowered) < config.SPELLCHECK_MIN_WORD_LENGTH:
        return True
    if lowered in config.SPELLCHECK_EXTRA_WORDS:
        return True
    # Avoid "correcting" acronyms and proper/product names such as MCP or OpenAI.
    if original.isupper() or any(char.isupper() for char in original[1:]):
        return True
    return False


def _correct_word(match: re.Match[str]) -> str:
    original = match.group(0)
    lowered = original.lower()
    checker = _get_spellchecker()

    if checker is None or _should_preserve_word(original, lowered):
        return lowered
    if lowered in checker:
        return lowered

    correction = checker.correction(lowered)
    return correction.lower() if correction else lowered


def normalize_for_exact_match(question: str) -> str:
    """Create the canonical key used by the exact-ish cache.

    The comparison is case-insensitive, ignores periods and commas, collapses
    whitespace, and performs a conservative dictionary spelling correction.
    """
    without_periods_and_commas = question.translate(_REMOVE_FOR_EXACT)
    corrected = _WORD_RE.sub(_correct_word, without_periods_and_commas)
    return " ".join(corrected.lower().split())
