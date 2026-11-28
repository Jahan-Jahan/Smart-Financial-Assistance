"""Keyword matching helpers shared by the classifier and the necessity scorer.

Plain substring checks (`"bar" in text`) produce false positives such as
"Barnes & Noble" or "barber" matching the keyword "bar", and "current" matching
"rent". These helpers match whole words / whole phrases only.
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache(maxsize=4096)
def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Compile a pattern matching `keyword` only when it is not glued to other
    word characters. Works for multi-word phrases and keywords with symbols
    such as "disney+"."""
    return re.compile(rf"(?<!\w){re.escape(keyword.lower())}(?!\w)")


def contains_keyword(text: str, keyword: str) -> bool:
    return keyword_pattern(keyword).search(text.lower()) is not None


def find_keywords(text: str, keywords: list[str] | tuple[str, ...]) -> list[str]:
    """Return the keywords present in `text` (whole-word match), in input order."""
    lowered = text.lower()
    return [kw for kw in keywords if keyword_pattern(kw).search(lowered)]
